// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/architectures/ordinary_decoder.h"

#include <map>

namespace hrx::loom_port::internal {
namespace {

struct Mistral5TpPlan {
  bool gdp = false;
  bool sparse = false;
  bool output = false;
  uint64_t gdp_heads = 0;
  uint64_t sparse_heads = 0;
  uint64_t local_vocab = 0;
  uint64_t output_shard_bytes = 0;
};

Mistral5TpPlan ComputeTpPlan(const model::ModelDescriptor &m,
                             const ConfigurationSettings &settings) {
  Mistral5TpPlan plan;
  if (!m.mistral5 || !m.ssm || !m.routed_experts || m.layers.size() != 40)
    return plan;
  const uint64_t world = settings.serving_world_size;
  plan.gdp_heads = m.ssm->key_heads;
  for (const auto &layer : m.layers) {
    if (layer.kind == model::LayerKind::kAttention) {
      plan.sparse_heads = layer.query_heads;
      break;
    }
  }
  const auto *head = Role(m.globals, "output");
  plan.local_vocab = m.vocabulary_size;
  plan.output_shard_bytes = head ? head->byte_size : 0;
  if (!world || world <= 1 || !head)
    return plan;
  // Sparse head sharding currently has specialized kernels for four local
  // query heads (16 heads across four ranks). Other divisible worlds keep the
  // replicated sparse attention path and still shard GDP attention/head.
  plan.sparse = plan.sparse_heads == 16 && (plan.sparse_heads % world) == 0 &&
                (plan.sparse_heads / world) == 4 && m.key_head_width == 256 &&
                m.value_head_width == 256;
  plan.gdp = plan.gdp_heads == 24 && (plan.gdp_heads % world) == 0 &&
             m.ssm->value_heads == plan.gdp_heads &&
             m.mistral5->gdp_updates == 3 && m.mistral5->gdp_key_width == 128 &&
             m.mistral5->gdp_value_width == 64;
  plan.output = m.vocabulary_size % world == 0 &&
                (m.vocabulary_size / world) >= 256 &&
                head->byte_size % world == 0;
  if (plan.output) {
    plan.local_vocab = m.vocabulary_size / world;
    plan.output_shard_bytes = head->byte_size / world;
  } else {
    plan.local_vocab = m.vocabulary_size;
    plan.output_shard_bytes = head->byte_size;
  }
  return plan;
}

// The descriptor has already assigned semantic roles to physical names.
// Keep checkpoint spellings out of the numerical graph.
bool BindWeights(Producer &p, const model::ModelDescriptor &m,
                 const Mistral5TpPlan &tp, uint64_t world) {
  std::map<std::string, std::vector<std::vector<uint64_t>>> shapes;
  for (const auto &layer : m.layers) {
    const bool gdp = layer.kind == model::LayerKind::kGatedDeltaProduct;
    for (const auto &[role, tensor] : layer.tensors) {
      if (!p.Parameter(tensor, role, layer.index))
        return false;
      if (tensor.normalized_extents[1] > 1 &&
          tensor.normalized_extents[2] == 1 &&
          role != "mixer_retention_matrix" && role != "ffn_retention_matrix" &&
          role.find("convolution") == std::string::npos)
        p.Projection(tensor, tensor.normalized_extents[0],
                     tensor.normalized_extents[1]);
      auto &rows = shapes[role];
      if (rows.empty()) {
        rows.resize(m.layers.size(), {0, 0});
        p.text << "template.decl @mistral5.weight." << role
               << "(%layer: index, %parameters: buffer) -> (buffer)\n";
      }
      rows[layer.index] = {tensor.storage_type, tensor.byte_size};

      const bool expert_shard = role == "expert_up" || role == "expert_down";
      bool dense_shard = false;
      bool update_major = false;
      bool column_shard = false;
      uint64_t column_rows = 0;
      if (!expert_shard && world > 1 && tensor.byte_size % world == 0) {
        if (gdp && tp.gdp) {
          if (role == "query" || role == "gdp_gate" || role == "gdp_decay" ||
              role == "gdp_decay_base" || role == "gdp_decay_bias" ||
              role == "gdp_output_norm") {
            dense_shard = true;
          } else if (role == "key" || role == "value" || role == "gdp_beta") {
            dense_shard = true;
            update_major = true;
          } else if (role == "attention_output") {
            dense_shard = true;
            column_shard = true;
            column_rows = tensor.normalized_extents[1];
          }
        } else if (!gdp && tp.sparse) {
          if (role == "query") {
            dense_shard = true;
          } else if (role == "attention_output") {
            dense_shard = true;
            column_shard = true;
            column_rows = tensor.normalized_extents[1];
          }
        }
      }

      p.text
          << "template.def<@mistral5.weight." << role << "> @mistral5.bind."
          << role << '_' << layer.index
          << "(%layer: index, %parameters: buffer) -> (buffer) where [eq(%layer, "
          << layer.index << ")] {\n";
      if (expert_shard || dense_shard) {
        // Routed expert banks and tensor-parallel dense projections are
        // partitioned by rank; the key suffix carries the shard coordinate and
        // the layout policy to package preparation.
        std::string key;
        if (expert_shard) {
          key = tensor.name + "#{}x{}";
        } else if (update_major) {
          key = tensor.name + "#u3r{}x{}";
        } else if (column_shard) {
          key = tensor.name + "#n" + std::to_string(column_rows) + "r{}x{}";
        } else {
          key = tensor.name + "#{}x{}";
        }
        p.text
            << "  %world = config.get @loom_port.serving.world_size : index\n"
            << "  %rank = config.get @loom_port.serving.rank : index\n"
            << "  %total = index.constant " << tensor.byte_size << " : index\n"
            << "  %shard = index.div %total, %world : index\n"
            << "  %value = command.parameter %parameters, \"" << key
            << "\"[%rank, %world] : view<[%shard]xi8>\n"
            << "  %binding = command.parameter.base %value : view<[%shard]xi8>"
               " -> buffer\n"
            << "  template.return %binding : buffer\n}\n";
      } else {
        p.text
            << "  %value = command.parameter %parameters, \"" << tensor.name
            << "\" : view<" << tensor.byte_size << "xi8>\n"
            << "  %binding = command.parameter.base %value : view<"
            << tensor.byte_size << "xi8> -> buffer\n"
            << "  template.return %binding : buffer\n}\n";
      }
    }
  }
  for (const auto &[role, rows] : shapes)
    p.KeyedLayerLookup("mistral5.shape." + role, rows);

  const auto *read = Role(m.globals, "residual_readout");
  if (!read || !p.Parameter(*read, "residual_readout", std::nullopt))
    return false;
  p.text
      << "template.decl @mistral5.final_read(%parameters: buffer) -> (buffer)\n"
         "template.def<@mistral5.final_read> @mistral5.bind.final_read"
         "(%parameters: buffer) -> (buffer) {\n"
      << "  %value = command.parameter %parameters, \"" << read->name
      << "\" : view<3xf32>\n"
         "  %binding = command.parameter.base %value : view<3xf32> -> buffer\n"
         "  template.return %binding : buffer\n}\n";
  const auto *head = Role(m.globals, "output");
  if (!head)
    return Fail(p.error, "missing Mistral5 output head");
  p.text << "template.decl @mistral5.weight.output(%parameters: buffer) -> "
            "(buffer)\n";
  if (tp.output) {
    p.text << "template.def<@mistral5.weight.output> @mistral5.bind.output"
              "(%parameters: buffer) -> (buffer) {\n"
           << "  %world = config.get @loom_port.serving.world_size : index\n"
           << "  %rank = config.get @loom_port.serving.rank : index\n"
           << "  %total = index.constant " << head->byte_size << " : index\n"
           << "  %shard = index.div %total, %world : index\n"
           << "  %value = command.parameter %parameters, \"" << head->name
           << "#{}x{}\"[%rank, %world] : view<[%shard]xi8>\n"
           << "  %binding = command.parameter.base %value : view<[%shard]xi8>"
              " -> buffer\n"
           << "  template.return %binding : buffer\n}\n";
  } else {
    p.text << "template.def<@mistral5.weight.output> @mistral5.bind.output"
              "(%parameters: buffer) -> (buffer) {\n"
           << "  %value = command.parameter %parameters, \"" << head->name
           << "\" : view<" << head->byte_size << "xi8>\n"
           << "  %binding = command.parameter.base %value : view<"
           << head->byte_size << "xi8> -> buffer\n"
           << "  template.return %binding : buffer\n}\n";
  }
  return true;
}

uint64_t AlignState(uint64_t size) { return (size + 255) / 256 * 256; }

} // namespace

bool EmitMistral5Facts(Producer &p, const model::ModelDescriptor &m,
                       const ConfigurationSettings &settings,
                       const model::ArchitectureSpec &spec) {
  if (!m.mistral5 || !m.ssm || !m.routed_experts || m.layers.size() != 40 ||
      m.embedding_width != 3072 || m.ssm->key_heads != 24 ||
      m.ssm->value_heads != 24 || m.ssm->convolution_kernel != 4 ||
      m.mistral5->gdp_key_width != 128 || m.mistral5->gdp_value_width != 64 ||
      m.mistral5->gdp_updates != 3 || m.key_head_width != 256 ||
      m.value_head_width != 256 || settings.token_capacity > 512 ||
      settings.context_capacity > spec.context_limit)
    return Fail(p.error, "unsupported Mistral 5 trunk geometry");
  if (!settings.serving_world_size || settings.serving_world_size > 32 ||
      (512 % settings.serving_world_size) != 0)
    return Fail(p.error,
                "Mistral 5 serving world size must divide 512 experts");
  const auto *embedding_tensor = Role(m.globals, "token_embedding");
  const auto *head = Role(m.globals, "output");
  const auto *norm = Role(m.globals, "output_norm");
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts head_projection;
  if (!embedding_tensor || !head || !norm)
    return Fail(p.error, "missing Mistral 5 embedding, head or output norm");
  if (!CheckOrdinaryEmbedding(*embedding_tensor, m.embedding_width,
                              m.vocabulary_size, &embedding, p.error) ||
      !CheckCanonicalProjection(*head, m.embedding_width, m.vocabulary_size,
                                &head_projection, p.error) ||
      !p.Parameter(*embedding_tensor, "token_embedding", std::nullopt) ||
      !p.Parameter(*head, "output", std::nullopt) ||
      !p.Parameter(*norm, "output_norm", std::nullopt))
    return false;
  p.Projection(*head, m.embedding_width, m.vocabulary_size);
  const auto tp = ComputeTpPlan(m, settings);
  if (!BindWeights(p, m, tp, settings.serving_world_size))
    return false;
  p.Index("mistral5.gdp_tp", tp.gdp ? 1 : 0);
  p.Index("mistral5.gdp_heads",
          tp.gdp ? tp.gdp_heads / settings.serving_world_size : tp.gdp_heads);
  p.Index("mistral5.sparse_tp", tp.sparse ? 1 : 0);
  p.Index("mistral5.sparse_heads",
          tp.sparse ? tp.sparse_heads / settings.serving_world_size
                    : tp.sparse_heads);
  p.Index("mistral5.output_tp", tp.output ? 1 : 0);
  p.Index("mistral5.output_local_vocab", tp.local_vocab);
  p.Index("mistral5.output_local_bytes", tp.output_shard_bytes);

  const auto &facts = *m.mistral5;
  const auto &ssm = *m.ssm;
  const auto q = ssm.key_heads * facts.gdp_key_width;
  const auto k = q * facts.gdp_updates;
  const auto v = ssm.inner_width * facts.gdp_updates;
  const auto layer_bytes = AlignState(4 * ssm.recurrent_state_elements) +
                           AlignState(6 * q) + AlignState(6 * k) +
                           AlignState(6 * v);
  std::vector<std::vector<uint64_t>> routes;
  uint64_t recurrent = 0, sparse = 0;
  for (const auto &layer : m.layers) {
    const bool gdp = layer.kind == model::LayerKind::kGatedDeltaProduct;
    const auto ffn = facts.physical_blocks[layer.index].ffn_kind;
    const auto *keep = Role(layer.tensors, "mixer_retention_matrix");
    const auto *ffn_keep = Role(layer.tensors, "ffn_retention_matrix");
    const auto mode = [](const auto *tensor) {
      return tensor ? (tensor->storage_type == 1 ? 2 : 1) : 0;
    };
    routes.push_back({gdp, gdp ? recurrent++ : sparse++,
                      static_cast<uint64_t>(ffn), uint64_t(mode(keep)),
                      uint64_t(mode(ffn_keep))});
  }
  if (recurrent != 32 || sparse != 8)
    return Fail(p.error, "unsupported Mistral 5 mixer schedule");

  // Multi-device serving defaults: one rank with no collective arena.
  p.Index("loom_port.serving.rank", 0);
  p.Index("loom_port.serving.world_size", 1);
  p.Index("loom_port.serving.build_world_size", settings.serving_world_size);
  p.Index("loom_port.serving.collective_base", 0, "i64");
  p.Index("loom_port.serving.collective_bytes", 0, "offset");

  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(settings.token_capacity, settings.context_capacity,
                             &layout, p.error))
    return false;
  // Shared preparation keeps row history and progress records below
  // layout.cache_base. Recurrent state shares that private arena, so place it
  // after the complete preparation header rather than at the legacy offset.
  const uint64_t recurrent_origin = AlignState(layout.cache_base);
  const auto recurrent_bytes = recurrent * layer_bytes;
  const auto cache_base = recurrent_origin + recurrent_bytes;
  // The sparse cache kernels consume the full 17-bit physical page map.
  constexpr uint64_t kPlanesPerLayer = 3;
  const uint64_t kv_width = m.key_head_width;
  if (Producer::OrdinaryPoolGeometryFits(Producer::kWidePoolCapacityLimit,
                                         sparse, kPlanesPerLayer, kv_width,
                                         cache_base))
    p.pool_capacity_limit = Producer::kWidePoolCapacityLimit;
  EmitDecoderRootFacts(p, m, settings, spec, embedding);
  EmitDecoderStateFacts(p, m, settings, layout, sparse, kv_width, cache_base,
                        recurrent_origin, recurrent_bytes, 0, kPlanesPerLayer);
  p.KeyedLayerLookup("mistral5.layer", routes);
  p.Index("mistral5.layer_state_bytes", layer_bytes, "offset");
  p.Index("mistral5.split_convolution",
          facts.storage_layout == model::Mistral5StorageLayout::kExpandedDense);
  // Both fused GGUFs store ssm_a as -exp(A_log); only the expanded-dense
  // layout keeps the raw gdp_a_log parameter.
  p.Index("mistral5.gdp_baked_decay",
          facts.storage_layout !=
              model::Mistral5StorageLayout::kExpandedDense);
  p.Index("mistral5.baked_residual",
          facts.storage_layout ==
              model::Mistral5StorageLayout::kFusedMatrixRetention);
  return true;
}

} // namespace hrx::loom_port::internal
