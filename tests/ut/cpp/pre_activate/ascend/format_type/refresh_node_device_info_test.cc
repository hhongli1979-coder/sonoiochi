/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "common/backend_common_test.h"
#include "operator/ops.h"
#include "debug/anf_ir_dump.h"
#include "kernel/kernel_build_info.h"
#include "common/py_func_graph_fetcher.h"
#include "utils/utils.h"
#include "pre_activate/common/optimizer.h"
#include "pre_activate/common/pass_manager.h"
#include "session/anf_runtime_algorithm.h"
#include "device/kernel_info.h"

#define private public
#define protected public
#include "pre_activate/ascend/format_type/refresh_node_device_info.h"
#undef private
#undef protected

namespace mindspore {
namespace opt {
using KernelBuildInfoBuilder = kernel::KernelBuildInfo::KernelBuildInfoBuilder;
using KernelBuildInfo = kernel::KernelBuildInfo;
namespace {
std::shared_ptr<KernelBuildInfo> GetKernelBuildInfo(const std::string &format, TypeId type) {
  KernelBuildInfoBuilder builder;
  builder.SetInputsFormat({format});
  builder.SetInputsDeviceType({type});
  builder.SetOutputsFormat({format});
  builder.SetOutputsDeviceType({type});
  return builder.Build();
}
void MockKerleSelect(const KernelGraphPtr &graph) {
  auto build_info_5d = GetKernelBuildInfo(kOpFormat_NC1HWC0, kFloat16->type_id());
  auto build_info_default = GetKernelBuildInfo(kOpFormat_DEFAULT, kInt16->type_id());
  auto build_info_nz = GetKernelBuildInfo(kOpFormat_FRAC_NZ, kInt32->type_id());
  std::vector<std::shared_ptr<KernelBuildInfo>> build_info_list_1 = {build_info_5d, build_info_5d, build_info_default};
  std::vector<std::shared_ptr<KernelBuildInfo>> build_info_list_2 = {build_info_default, build_info_5d, build_info_nz};
  std::vector<AnfNodePtr> node_list = TopoSort(graph->get_return());
  std::vector<AnfNodePtr> parameter_valuenode_list;
  std::map<AnfNodePtr, std::vector<AnfNodePtr>> users;
  for (const auto &node : node_list) {
    if (node->isa<Parameter>()) {
      parameter_valuenode_list.push_back(node);
      continue;
    }
    if (node->isa<ValueNode>()) {
      auto value_node = node->cast<ValueNodePtr>();
      auto node_value = value_node->value();
      if (node_value->isa<Primitive>()) {
        continue;
      }
      parameter_valuenode_list.push_back(node);
    } else {
      auto cnode = node->cast<CNodePtr>();
      for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(cnode); ++index) {
        auto input_node = AnfAlgo::GetInputNode(cnode, index);
        if (users.find(input_node) != users.end()) {
          users[input_node].push_back(cnode);
        } else {
          users[input_node] = {node};
        }
      }
    }
  }
  if (parameter_valuenode_list.size() != 3) {
    MS_LOG(EXCEPTION) << "input must be three!";
  }
  bool first_three = true;
  for (const auto &node : parameter_valuenode_list) {
    if (users.find(node) == users.end()) {
      MS_LOG(EXCEPTION) << "Cannot find the node [" << node->DebugString() << "] in the graph manager's node used map!";
    }
    auto users_list = users[node];
    if (users_list.size() == 1) {
      AnfAlgo::SetSelectKernelBuildInfo(build_info_5d, users_list[0].get());
    } else if (users_list.size() == 3 && first_three) {
      size_t idx = 0;
      for (const auto &next_node : users_list) {
        AnfAlgo::SetSelectKernelBuildInfo(build_info_list_1[idx++], next_node.get());
      }
      first_three = false;
    } else if (users_list.size() == 3 && !first_three) {
      size_t idx = 0;
      for (const auto &next_node : users_list) {
        AnfAlgo::SetSelectKernelBuildInfo(build_info_list_2[idx++], next_node.get());
      }
    } else {
      MS_LOG(EXCEPTION) << "the node output is not three";
    }
  }
}
}  // namespace
class TestHWRefreshNodeDeviceInfo : public BackendCommon {
 public:
  TestHWRefreshNodeDeviceInfo() : getPyFun_("gtest_input.pre_activate.refresh_node_device_info", true) {}
  ~TestHWRefreshNodeDeviceInfo() override = default;
  UT::PyFuncGraphFetcher getPyFun_;
};

TEST_F(TestHWRefreshNodeDeviceInfo, test_refresh_node_device_info_test) {
  auto g = getPyFun_.CallAndParseRet("test_refresh_parameter_dtype", "before");
  MS_EXCEPTION_IF_NULL(g);
  std::vector<int> shp{2, 32, 224, 224};
  auto x_abstract = std::make_shared<abstract::AbstractTensor>(kFloat16, shp);
  AbstractBasePtrList args_spec_list = {x_abstract, x_abstract, x_abstract};
  auto fg = GetKernelGraph(g, args_spec_list);
  MS_EXCEPTION_IF_NULL(fg);
  MockKerleSelect(fg);
  auto graph_optimizer = std::make_shared<opt::GraphOptimizer>();
  auto pass_manager = std::make_shared<opt::PassManager>();
  pass_manager->AddPass(std::make_shared<opt::RefreshNodeDeviceInfo>());
  graph_optimizer->AddPassManager(pass_manager);
  auto new_g = graph_optimizer->Optimize(fg);
  auto g_after = getPyFun_.CallAndParseRet("test_refresh_parameter_dtype", "after");
  MS_EXCEPTION_IF_NULL(g_after);
  EXPECT_TRUE(CheckEqualGraph(g_after, new_g));
}
}  // namespace opt
}  // namespace mindspore