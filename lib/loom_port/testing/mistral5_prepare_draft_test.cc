// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "gtest/gtest.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/prepare_vm.h"
#include "loomc/loomc.h"
#include "loomc/target/vm.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace hrx::loom_port::testing {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
using Module = Owner<loomc_module_t, loomc_module_release>;
bool Ok(loomc_status_t status) {
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    const auto m = loomc_status_message(status);
    ADD_FAILURE() << std::string(m.data, m.size);
  }
  loomc_status_free(status);
  return ok;
}
bool Succeeded(loomc_result_t *result) {
  if (result && loomc_result_succeeded(result))
    return true;
  if (result)
    for (size_t i = 0; i < loomc_result_diagnostic_count(result); ++i) {
      const auto *d = loomc_result_diagnostic_at(result, i);
      ADD_FAILURE() << std::string(d->message.data, d->message.size);
    }
  return false;
}
std::string Path(const char *leaf) {
  std::filesystem::path root =
      std::getenv("TEST_SRCDIR") ? std::getenv("TEST_SRCDIR") : ".";
  root /=
      std::getenv("TEST_WORKSPACE") ? std::getenv("TEST_WORKSPACE") : "_main";
  return (root / "lib/architectures/mistral5" / leaf).string();
}
std::vector<int64_t> Words64(const std::vector<uint8_t> &bytes) {
  EXPECT_EQ(bytes.size() % 8, 0u);
  std::vector<int64_t> out;
  for (size_t i = 0; i + 8 <= bytes.size(); i += 8) {
    uint64_t v = 0;
    for (unsigned j = 0; j < 8; ++j)
      v |= uint64_t(bytes[i + j]) << (j * 8);
    out.push_back(static_cast<int64_t>(v));
  }
  return out;
}
std::vector<int32_t> Words32(const std::vector<uint8_t> &bytes) {
  EXPECT_EQ(bytes.size() % 4, 0u);
  std::vector<int32_t> out;
  for (size_t i = 0; i + 4 <= bytes.size(); i += 4) {
    uint32_t v = 0;
    for (unsigned j = 0; j < 4; ++j)
      v |= uint32_t(bytes[i + j]) << (j * 8);
    out.push_back(static_cast<int32_t>(v));
  }
  return out;
}
const char kConfig[] = R"LOOM(
config.def @loom_port.serving.hidden_size = 3072 : index
config.def @loom_port.serving.layer_count = 40 : index
config.def @loom_port.serving.kv_size = 256 : index
config.def @loom_port.serving.history_capacity = 128 : index
config.def @loom_port.serving.token_capacity = 128 : index
config.def @loom_port.serving.cache_capacity = 512 : index
config.def @loom_port.serving.pool_capacity = 0 : index
config.def @loom_port.serving.max_pool_capacity = 0 : index
config.def @loom_port.serving.cache_base = 0 : offset
config.def @loom_port.serving.map_origin = 0 : offset
config.def @loom_port.serving.recurrent_origin = 0 : offset
config.def @loom_port.serving.recurrent_bytes = 0 : index
func.decl import("prepare") @source(%directory: buffer, %path: buffer) -> (i32)
func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)
global.rodata.def @loom_port.empty = bytes("")
func.def public @loom_port.config.weight_source(%primary: buffer) -> (i32) {
  %empty = global.load @loom_port.empty : buffer
  %source = func.call @source(%empty, %primary) : (buffer, buffer) -> (i32)
  func.return %source : i32
}
global.rodata.def @terminal_marker = bytes("23")
func.def public @loom_port.tokens.terminal_marker() -> (buffer) {
  %value = global.load @terminal_marker : buffer
  func.return %value : buffer
}
)LOOM";

class Mistral5PrepareDraftTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(Ok(loomc_target_environment_create_vm(loomc_allocator_system(),
                                                      &environment_)));
    loomc_context_target_options_t target{};
    target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target.target_environment = environment_;
    loomc_context_options_t options{};
    options.next = &target;
    ASSERT_TRUE(Ok(
        loomc_context_create(&options, loomc_allocator_system(), &context_)));
    ASSERT_TRUE(Ok(
        loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace_)));
  }
  void TearDown() override {
    if (workspace_)
      loomc_workspace_release(workspace_);
    if (context_)
      loomc_context_release(context_);
    if (environment_)
      loomc_target_environment_release(environment_);
  }
  Module Link() {
    loomc_source_options_t source_options{};
    source_options.format = LOOMC_SOURCE_FORMAT_TEXT;
    source_options.identifier = loomc_make_cstring_view("mistral5-config");
    source_options.contents =
        loomc_make_byte_span(kConfig, sizeof(kConfig) - 1);
    source_options.storage = LOOMC_SOURCE_STORAGE_COPY;
    loomc_source_t *raw_source = nullptr;
    if (!Ok(loomc_source_create(&source_options, loomc_allocator_system(),
                                &raw_source)))
      return {nullptr, loomc_module_release};
    Owner<loomc_source_t, loomc_source_release> source(raw_source,
                                                       loomc_source_release);
    loomc_module_t *config = nullptr;
    loomc_result_t *raw_result = nullptr;
    if (!Ok(loomc_module_deserialize_from_source(
            context_, workspace_, source.get(), nullptr,
            loomc_allocator_system(), &config, &raw_result)))
      return {nullptr, loomc_module_release};
    Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                       loomc_result_release);
    if (!Succeeded(raw_result))
      return {nullptr, loomc_module_release};
    Module config_module(config, loomc_module_release);
    const auto path = Path("prepare_library.loombc");
    loomc_module_t *prepare = nullptr;
    raw_result = nullptr;
    if (!Ok(loomc_module_deserialize_from_path(
            context_, workspace_, loomc_make_cstring_view(path.c_str()),
            nullptr, loomc_allocator_system(), &prepare, &raw_result)))
      return {nullptr, loomc_module_release};
    result.reset(raw_result);
    if (!Succeeded(raw_result))
      return {nullptr, loomc_module_release};
    Module prepare_module(prepare, loomc_module_release);
    loomc_link_module_provider_t providers[] = {
        {config_module.get(), loomc_make_cstring_view("config"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {prepare_module.get(), loomc_make_cstring_view("prepare"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT}};
    loomc_linker_t *linker = nullptr;
    if (!Ok(loomc_linker_create(context_, nullptr, loomc_allocator_system(),
                                &linker)))
      return {nullptr, loomc_module_release};
    Owner<loomc_linker_t, loomc_linker_release> own_linker(linker,
                                                           loomc_linker_release);
    const auto root = loomc_make_cstring_view("prepare");
    loomc_link_options_t options{};
    options.type = LOOMC_STRUCTURE_TYPE_LINK_OPTIONS;
    options.structure_size = sizeof(options);
    options.mode = LOOMC_LINK_MODE_LINK;
    options.module_providers = providers;
    options.module_provider_count = 2;
    options.root_symbols = &root;
    options.root_symbol_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_module_t *linked = nullptr;
    raw_result = nullptr;
    auto status = loomc_link_module(own_linker.get(), workspace_, &options,
                                    &linked, &raw_result);
    if (!Ok(status))
      return {nullptr, loomc_module_release};
    result.reset(raw_result);
    if (!Succeeded(raw_result))
      return {nullptr, loomc_module_release};
    return Module(linked, loomc_module_release);
  }
  loomc_target_environment_t *environment_ = nullptr;
  loomc_context_t *context_ = nullptr;
  loomc_workspace_t *workspace_ = nullptr;
};

TEST_F(Mistral5PrepareDraftTest, DeclaresDraftStagesAndStorage) {
  auto module = Link();
  ASSERT_TRUE(module);
  PreparationRequest request;
  request.prefill = 128;
  request.context = 512;
  request.pool = 0;
  request.rows = 1;
  request.pins = 0;
  request.draft_depth = 3;
  request.span_capacity = 1;
  PreparationObservation out;
  std::string error;
  ASSERT_TRUE(RunPreparation(environment_, context_, workspace_,
                             module.get(), request, &out, &error))
      << error;
  EXPECT_EQ(out.shared, 8);
  ASSERT_EQ(out.stages.size(), 10u);
  EXPECT_EQ(out.stages[8].root, "mistral5_mtp_propose");
  EXPECT_EQ(out.stages[8].tag, 0);
  EXPECT_EQ(out.stages[9].root, "mistral5_mtp_accept");
  EXPECT_EQ(out.stages[9].tag, 1);
  const auto state = Words32(out.buffers[0]);
  ASSERT_EQ(state.size(), 19u);
  EXPECT_EQ(state[16], out.stages[8].id);
  EXPECT_EQ(state[17], 3);
  const auto allocations = Words64(out.buffers[2]);
  ASSERT_EQ(allocations.size(), 33u);
  EXPECT_EQ(allocations[7 * 3 + 0], 1024);
  EXPECT_EQ(allocations[7 * 3 + 1], 256);
  EXPECT_EQ(allocations[7 * 3 + 2], 1024);
  EXPECT_EQ(allocations[8 * 3 + 0], 2048);
  EXPECT_EQ(allocations[9 * 3 + 0], 1024);
  EXPECT_EQ(allocations[10 * 3 + 0], 512);
  const auto geometry = Words64(out.buffers[6]);
  ASSERT_EQ(geometry.size(), 13u);
  EXPECT_EQ(geometry[3], 1024);
  bool found_depth = false;
  for (const auto &config : out.configurations) {
    if (config.stage == out.stages[8].id) {
      EXPECT_EQ(config.key, "mistral5.mtp.depth");
      EXPECT_EQ(config.value, 3);
      found_depth = true;
    }
  }
  EXPECT_TRUE(found_depth);
}

TEST_F(Mistral5PrepareDraftTest, RejectsInvalidDraftDepth) {
  auto module = Link();
  ASSERT_TRUE(module);
  for (int32_t depth : {16, -1}) {
    PreparationRequest request;
    request.draft_depth = depth;
    PreparationObservation out;
    std::string error;
    EXPECT_FALSE(RunPreparation(environment_, context_, workspace_,
                                module.get(), request, &out, &error));
    EXPECT_EQ(out.requirements, std::vector<int32_t>{0});
  }
}
} // namespace
} // namespace hrx::loom_port::testing
