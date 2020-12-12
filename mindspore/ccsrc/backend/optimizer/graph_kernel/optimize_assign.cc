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
#include "backend/optimizer/graph_kernel/optimize_assign.h"

#include <algorithm>
#include <vector>
#include <string>

#include "base/core_ops.h"
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/graph_kernel/graph_kernel_helper.h"

namespace mindspore {
namespace opt {
namespace {
void ReplaceAssignByInplaceAssignInGraphkernel(const FuncGraphPtr &func_graph) {
  auto todos = TopoSort(func_graph->get_return());
  std::reverse(todos.begin(), todos.end());
  for (const auto &n : todos) {
    if (!AnfAlgo::CheckPrimitiveType(n, prim::kPrimAssign)) {
      continue;
    }
    auto cnode = n->cast<CNodePtr>();
    cnode->set_input(kAnfPrimitiveIndex, std::make_shared<ValueNode>(std::make_shared<Primitive>("InplaceAssign")));
    cnode->add_input(cnode->input(2));
    AnfAlgo::SetNodeAttr("fake_output", MakeValue(true), cnode);

    std::vector<std::string> inputs_format;
    std::vector<TypeId> inputs_type;
    auto inputs = cnode->inputs();
    for (size_t i = 1; i < inputs.size(); ++i) {
      auto kernel_with_index = AnfAlgo::VisitKernel(inputs[i], 0);
      auto input_format = AnfAlgo::GetOutputFormat(kernel_with_index.first, kernel_with_index.second);
      inputs_format.push_back(input_format);
      auto input_type = AnfAlgo::GetOutputDeviceDataType(kernel_with_index.first, kernel_with_index.second);
      inputs_type.push_back(input_type);
    }
    auto output_format = AnfAlgo::GetOutputFormat(cnode, 0);
    auto output_type = AnfAlgo::GetOutputDeviceDataType(cnode, 0);

    kernel::KernelBuildInfo::KernelBuildInfoBuilder graph_info_builder;
    graph_info_builder.SetInputsFormat(inputs_format);
    graph_info_builder.SetInputsDeviceType(inputs_type);
    graph_info_builder.SetOutputsFormat({output_format});
    graph_info_builder.SetOutputsDeviceType({output_type});
    graph_info_builder.SetProcessor(AnfAlgo::GetProcessor(cnode));
    graph_info_builder.SetKernelType(KernelType::AKG_KERNEL);
    graph_info_builder.SetFusionType(kernel::FusionType::OPAQUE);
    auto graph_selected_info = graph_info_builder.Build();

    AnfAlgo::SetSelectKernelBuildInfo(graph_selected_info, cnode.get());
    break;
  }
}

bool HasDataUser(AnfNodeIndexSet users, FuncGraphManagerPtr mng) {
  for (auto user : users) {
    auto username = AnfAlgo::GetCNodePrimitive(user.first)->name();
    if ((username == "Depend" && user.second == kDependAttachNodeIndex) || username == "ControlDepend") {
      continue;
    }
    if (username == "make_tuple" && !HasDataUser(mng->node_users()[user.first], mng)) {
      continue;
    }
    return true;
  }
  return false;
}

bool RepalceAssignByInplaceAssign(const FuncGraphPtr &func_graph) {
  auto todos = TopoSort(func_graph->get_return());
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);

  for (const auto &n : todos) {
    if (!AnfAlgo::IsGraphKernel(n)) {
      continue;
    }

    auto cnode = n->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto graph_kernel_fg = GetValueNode<FuncGraphPtr>(cnode->input(kAnfPrimitiveIndex));
    auto fg_flag_val = graph_kernel_fg->get_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL);
    auto fg_name = GetValue<std::string>(fg_flag_val);
    // Assign is the last operator
    if (fg_name.find("_Assign_fusion") == fg_name.npos) {
      continue;
    }

    // Return data is not used
    auto users = mng->node_users()[cnode];
    if (HasDataUser(users, mng)) {
      continue;
    }

    auto pos = fg_name.find("_Assign_fusion");
    fg_name.insert(pos + 1, "Inplace");
    graph_kernel_fg->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue(fg_name));

    ReplaceAssignByInplaceAssignInGraphkernel(graph_kernel_fg);

    return true;
  }
  return false;
}
}  // namespace

bool OptimizeAssign::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(func_graph, true);
    func_graph->set_manager(mng);
  }
  return RepalceAssignByInplaceAssign(func_graph);
}
}  // namespace opt
}  // namespace mindspore
