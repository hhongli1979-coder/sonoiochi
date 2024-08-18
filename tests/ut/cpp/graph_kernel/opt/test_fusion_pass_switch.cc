/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <map>
#include <string>

#include "graph_kernel/common/graph_kernel_common_test_suite.h"
#include "utils/ms_context.h"
#include "common/graph_optimizer_test_framework.h"
#include "backend/common/graph_kernel/graph_kernel_flags.h"
#include "backend/common/graph_kernel/core/graph_kernel_pass_holder.h"
#include "backend/common/graph_kernel/core/graph_kernel_pass_manager.h"
#include "include/backend/optimizer/optimizer.h"
#include "ir/anf.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "pre_activate/common/pattern_to_pattern_pass_utils.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore::graphkernel::test {
namespace {
class TestPass : public opt::Pass {
 public:
  explicit TestPass(const std::string &pass_name = "test_pass") : Pass(pass_name) {}
  ~TestPass() override = default;
  bool Run(const FuncGraphPtr &graph) override {
    auto mng = graph->manager();
    MS_EXCEPTION_IF_NULL(mng);
    bool changed = false;
    auto todos = TopoSort(graph->get_return());
    for (const auto &node : todos) {
      if (!IsPrimitiveCNode(node, prim::kPrimAbs)) {
        continue;
      }

      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);

      auto new_node = graph->NewCNode({NewValueNode(prim::kPrimNeg), cnode->input(1)});
      MS_EXCEPTION_IF_NULL(new_node);
      mng->Replace(node, new_node);

      changed = true;
    }

    return changed;
  }
};

class CommonPassHolder : public graphkernel::TransformPassHolder {
 public:
  CommonPassHolder() = default;
  ~CommonPassHolder() override = default;

  std::vector<opt::PassPtr> GetFusionPasses() override {
    static std::vector<opt::PassPtr> passes;

    if (passes.empty()) {
      passes.push_back(std::make_shared<TestPass>());
    }

    return passes;
  }
};

GRAPH_KERNEL_PASS_HOLDER_REGISTER(graphkernel::Backend::Common, CommonPassHolder);

void Init(bool switch_off) {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  context->set_param<std::string>(MS_CTX_DEVICE_TARGET, kAscendDevice);

  if (switch_off) {
    std::map<std::string, std::string> jit_config;
    jit_config["graph_kernel_flags"] = "--disable_pass=test_pass";
    graphkernel::GraphKernelFlags::SaveJitConfig(jit_config);
  } else {
    std::map<std::string, std::string> jit_config;
    jit_config["graph_kernel_flags"] = "";
    graphkernel::GraphKernelFlags::SaveJitConfig(jit_config);
  }
}
}  // namespace

void TestPassSwitchCheck(opt::CheckPattern pattern) {
  test::ConstructGraph c;
  auto input_0 = c.NewTensorInput("input_0", kFloat16, {1, 1024, 11264});
  auto add = c.NewCNode("Abs", {input_0}, {});
  c.SetOutput(add);
  auto graph = c.GetGraph();
  ASSERT_NE(graph, nullptr);

  auto pm = std::make_shared<GraphKernelPassManager>(std::numeric_limits<size_t>::max(), "test");
  auto common_passes_holder = GraphKenrelPassRepo::GetInstance().Get(Backend::Common);
  ASSERT_NE(common_passes_holder, nullptr);
  auto passes = common_passes_holder->GetFusionPasses();
  for (const auto &pass : passes) {
    pm->Add(pass, OptLevel_0);
  }

  auto optimizer = std::make_shared<opt::GraphOptimizer>();
  optimizer->AddPassManager(pm);
  (void)optimizer->Optimize(graph);

  EXPECT_TRUE(pattern.build_pattern_map(c.GetGraph()->output()));
}

struct PassSwitchParams {
  bool switch_off;
  size_t type;  // 0: common, 1: ascend.
};

/// Feature: Test graph kernel fusion pass switch.
/// Description: Register fusion pass to graph kernel, switch on or off by flags.
/// Expectation: Get expected passes by type, control the passes by flags.
class TestPassSwitch : public GraphKernelCommonTestSuite, public testing::WithParamInterface<PassSwitchParams> {};

TEST_P(TestPassSwitch, pass_switch) {
  const auto &param = GetParam();

  Init(param.switch_off);
  if (param.type == 0) {
    if (param.switch_off) {
      opt::CheckPattern checker;
      checker.src_pattern_.AddVar("input_0").AddCNode("abs", {std::make_shared<Primitive>("Abs"), "input_0"});
      TestPassSwitchCheck(checker);
    } else {
      opt::CheckPattern checker;
      checker.src_pattern_.AddVar("input_0").AddCNode("neg", {std::make_shared<Primitive>("Neg"), "input_0"});
      TestPassSwitchCheck(checker);
    }
  } else if (param.type == 1) {
    auto ascend_passes_holder = GraphKenrelPassRepo::GetInstance().Get(Backend::Ascend);
    ASSERT_EQ(ascend_passes_holder, nullptr);
  } else {
    ASSERT_TRUE(false);
  }
}

INSTANTIATE_TEST_CASE_P(TestPassSwitchCases, TestPassSwitch,
                        testing::Values(PassSwitchParams{true, 0}, PassSwitchParams{true, 1},
                                        PassSwitchParams{false, 0}, PassSwitchParams{false, 1}));
}  // namespace mindspore::graphkernel::test
