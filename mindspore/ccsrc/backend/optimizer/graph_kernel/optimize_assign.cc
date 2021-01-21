/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include <tuple>

#include "base/core_ops.h"
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/graph_kernel/graph_kernel_helper.h"

namespace mindspore {
namespace opt {
namespace {
kernel::KernelBuildInfoPtr BuildSelectKernelBuildInfo(const std::vector<std::string> &inputs_format,
                                                      const std::vector<TypeId> &inputs_type,
                                                      const std::vector<std::string> &output_formats,
                                                      const std::vector<TypeId> &output_types, const CNodePtr &cnode) {
  kernel::KernelBuildInfo::KernelBuildInfoBuilder graph_info_builder;
  graph_info_builder.SetInputsFormat(inputs_format);
  graph_info_builder.SetInputsDeviceType(inputs_type);
  graph_info_builder.SetOutputsFormat(output_formats);
  graph_info_builder.SetOutputsDeviceType(output_types);
  graph_info_builder.SetProcessor(AnfAlgo::GetProcessor(cnode));
  graph_info_builder.SetKernelType(KernelType::AKG_KERNEL);
  graph_info_builder.SetFusionType(kernel::FusionType::OPAQUE);
  return graph_info_builder.Build();
}

// Update cnode's kernelinfo as one of its outputs is removed
void SetReduceOutKernelInfo(const CNodePtr &cnode, int64_t reduced_out_index, int64_t new_out_size) {
  std::vector<std::string> inputs_format;
  std::vector<TypeId> inputs_type;
  const auto &inputs = cnode->inputs();
  for (unsigned int i = 1; i < inputs.size(); ++i) {
    auto kernel_with_index = AnfAlgo::VisitKernel(inputs[i], 0);
    auto input_format = AnfAlgo::GetOutputFormat(kernel_with_index.first, kernel_with_index.second);
    inputs_format.push_back(input_format);
    auto input_type = AnfAlgo::GetOutputDeviceDataType(kernel_with_index.first, kernel_with_index.second);
    inputs_type.push_back(input_type);
  }

  std::vector<std::string> output_formats;
  std::vector<TypeId> output_types;
  for (unsigned int i = 0; i <= new_out_size; ++i) {
    if (i != reduced_out_index) {
      output_formats.push_back(AnfAlgo::GetOutputFormat(cnode, i));
      output_types.push_back(AnfAlgo::GetOutputDeviceDataType(cnode, i));
    }
  }

  auto graph_select_info = BuildSelectKernelBuildInfo(inputs_format, inputs_type, output_formats, output_types, cnode);
  AnfAlgo::SetSelectKernelBuildInfo(graph_select_info, cnode.get());
}

std::tuple<bool, int64_t, AnfNodePtr> InputsHasAssignAndAssignVal(const CNodePtr &out_cnode) {
  // Check output includes assign
  bool out_has_assign = false;
  AnfNodePtr assign_val;
  AnfNodePtr assign_parameter;
  for (auto out : out_cnode->inputs()) {
    if (IsPrimitiveCNode(out, prim::kPrimAssign)) {
      assign_val = out->cast<CNodePtr>()->input(2);
      assign_parameter = out->cast<CNodePtr>()->input(1);
      out_has_assign = true;
      break;
    }
  }
  if (!out_has_assign) {
    return std::make_tuple(false, 0, nullptr);
  }

  // Check output includes assign_val
  bool output_assign_val = false;
  int64_t tuple_input_index = 0;
  for (auto out : out_cnode->inputs()) {
    if (out.get() == assign_val.get()) {
      output_assign_val = true;
      break;
    }
    ++tuple_input_index;
  }
  if (!output_assign_val) {
    return std::make_tuple(false, 0, nullptr);
  }
  return std::make_tuple(true, tuple_input_index, assign_parameter);
}

bool IsPriorDependSatisfied(const AnfNodePtr &gk_node, const AnfNodePtr &par_user_node, const AnfNodePtr &exclude,
                            const FuncGraphManagerPtr &mng) {
  auto IncludeUser = [exclude](const AnfNodePtr &node) -> IncludeType {
    if (exclude == node) {
      return EXCLUDE;
    }
    return FOLLOW;
  };

  auto users = DeepUsersSearch(gk_node, IncludeUser, mng);
  return std::any_of(users.begin(), users.end(), [par_user_node](AnfNodePtr user) { return user == par_user_node; });
}

void AddControlDepend(const FuncGraphPtr &func_graph, const AnfNodePtr &gk_node, const AnfNodePtr &par_user_node,
                      const FuncGraphManagerPtr &mng) {
  AnfNodePtrList cd_inputs = {NewValueNode(prim::kPrimControlDepend), gk_node, par_user_node};
  auto cd_node = func_graph->NewCNode(cd_inputs);
  cd_node->set_abstract(gk_node->abstract());
  func_graph->AddNode(cd_node);
  AnfNodePtrList dep_inputs = {NewValueNode(prim::kPrimDepend), par_user_node, cd_node};
  auto dp_node = func_graph->NewCNode(dep_inputs);
  dp_node->set_abstract(par_user_node->abstract());
  func_graph->AddNode(dp_node);
  const auto &post_users = mng->node_users()[par_user_node];
  for (auto user : post_users) {
    (user.first)->cast<CNodePtr>()->set_input(user.second, dp_node);
  }
}

// Reduce output for first assign_val in GraphKernel
std::tuple<bool, int64_t, AnfNodePtr> ReduceOneOutput(const CNodePtr &fg_cnode) {
  auto graph_kernel_fg = GetValueNode<FuncGraphPtr>(fg_cnode->input(kAnfPrimitiveIndex));
  MS_EXCEPTION_IF_NULL(graph_kernel_fg);
  auto mng = graph_kernel_fg->manager();
  if (mng == nullptr) {
    mng = Manage(graph_kernel_fg, true);
    graph_kernel_fg->set_manager(mng);
  }

  auto out_node = graph_kernel_fg->output();
  if (!IsPrimitiveCNode(out_node, prim::kPrimMakeTuple)) {
    return std::make_tuple(false, 0, nullptr);
  }

  auto out_cnode = out_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(out_cnode);

  // Check output includes both assign and assign_val
  bool include_both;
  int64_t tuple_input_index;
  AnfNodePtr assign_parameter;
  std::tie(include_both, tuple_input_index, assign_parameter) = InputsHasAssignAndAssignVal(out_cnode);
  if (!include_both) {
    return std::make_tuple(false, 0, nullptr);
  }

  SetReduceOutKernelInfo(fg_cnode, tuple_input_index - 1, out_cnode->size() - 2);

  // get new output without assign_val
  std::vector<AnfNodePtr> output_args;
  for (unsigned int i = 0; i < out_cnode->size(); ++i) {
    if (i != tuple_input_index) {
      output_args.push_back(out_cnode->input(i));
    }
  }
  std::vector<AbstractBasePtr> output_abs;
  for (unsigned int i = 1; i < out_cnode->size(); ++i) {
    if (i != tuple_input_index) {
      output_abs.push_back(fg_cnode->abstract()->cast<abstract::AbstractTuplePtr>()->elements()[i - 1]);
    }
  }

  // set new ouput
  if (output_args.size() == 2) {
    fg_cnode->set_abstract(output_abs[0]);
    mng->Replace(out_node, output_args[1]);
    return make_tuple(true, tuple_input_index - 1, assign_parameter);
  }
  fg_cnode->set_abstract(std::make_shared<abstract::AbstractTuple>(output_abs));
  auto new_out = graph_kernel_fg->NewCNode(output_args);
  mng->Replace(out_node, new_out);
  return make_tuple(true, tuple_input_index - 1, assign_parameter);
}

auto GetitemIndex = [](AnfNodePtr getitem) -> int64_t {
  auto index_node = getitem->cast<CNodePtr>()->input(kInputNodeOutputIndexInTupleGetItem);
  auto value_ptr = GetValueNode(index_node);
  return GetValue<int64_t>(value_ptr);
};

void UpdateUsersOfGraphKernel(const FuncGraphPtr &func_graph, const AnfNodePtr &cnode, const FuncGraphManagerPtr &mng,
                              const AnfNodePtr &assign_to, int64_t removed_index) {
  // Check the removed output has data_user or not
  int64_t max_index = 0;
  bool has_data_user = false;
  auto users = mng->node_users()[cnode];
  for (auto user : users) {
    auto index = GetitemIndex(user.first);
    max_index = index > max_index ? index : max_index;
    if (index == removed_index) {
      const auto &assign_val_users = mng->node_users()[user.first];
      has_data_user = has_data_user || HasDataUser(assign_val_users, mng);
    }
  }

  // The removed output has data user, and left single output after remove
  if (has_data_user && max_index == 1) {
    for (auto user : users) {
      auto index = GetitemIndex(user.first);
      if (index == removed_index) {
        const auto &getitem_users = mng->node_users()[user.first];
        for (auto getitem_user : getitem_users) {
          AddControlDepend(func_graph, cnode, getitem_user.first, mng);
        }
        mng->Replace(user.first, assign_to);
      }
      mng->Replace(user.first, cnode);
    }
    return;
  }

  // The removed output has data user, and left multiple outputs after remove
  if (has_data_user && max_index > 1) {
    AnfNodePtr unremove_getitem;
    for (auto user : users) {
      if (GetitemIndex(user.first) != removed_index) {
        unremove_getitem = user.first;
        break;
      }
    }
    for (auto user : users) {
      auto index = GetitemIndex(user.first);
      if (index == removed_index) {
        for (auto getitem_user : mng->node_users()[user.first]) {
          if (IsPriorDependSatisfied(cnode, getitem_user.first, user.first, mng)) continue;
          AddControlDepend(func_graph, unremove_getitem, getitem_user.first, mng);
        }
        mng->Replace(user.first, assign_to);
      }
      if (index > removed_index) {
        (user.first)->cast<CNodePtr>()->set_input(kInputNodeOutputIndexInTupleGetItem, NewValueNode(index - 1));
        mng->RemoveRoots();
        mng->KeepRoots({func_graph});
      }
    }
    return;
  }

  // The removed output does not have data_user
  for (auto user : users) {
    auto index = GetitemIndex(user.first);
    if (max_index == 1) {
      mng->Replace(user.first, cnode);
      continue;
    }
    if (index > removed_index) {
      (user.first)->cast<CNodePtr>()->set_input(kInputNodeOutputIndexInTupleGetItem, NewValueNode(index - 1));
      continue;
    }
    if (index == removed_index) {
      (user.first)->cast<CNodePtr>()->set_input(kInputNodeOutputIndexInTupleGetItem, NewValueNode(int64_t(0)));
    }
  }

  return;
}

bool RepalceOutputByParameter(const FuncGraphPtr &func_graph) {
  auto todos = TopoSort(func_graph->get_return());
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);

  bool changed = false;

  for (const auto &n : todos) {
    if (!AnfAlgo::IsGraphKernel(n)) continue;

    auto cnode = n->cast<CNodePtr>();
    bool reduced = true;
    int64_t removed_index;
    AnfNodePtr assign_to;
    while (reduced) {
      // Remove assign_val from output
      std::tie(reduced, removed_index, assign_to) = ReduceOneOutput(cnode);
      if (!reduced) break;
      changed = true;
      UpdateUsersOfGraphKernel(func_graph, cnode, mng, assign_to, removed_index);
    }
  }
  return changed;
}

bool HasDataUserInGraphKernel(const AnfNodeIndexSet &users, const FuncGraphManagerPtr &mng) {
  MS_EXCEPTION_IF_NULL(mng);
  for (auto user : users) {
    if (IsPrimitiveCNode(user.first, prim::kPrimReturn)) continue;
    if ((IsPrimitiveCNode(user.first, prim::kPrimDepend) && user.second == kDependAttachNodeIndex) ||
        IsPrimitiveCNode(user.first, prim::kPrimControlDepend)) {
      continue;
    }
    if ((IsPrimitiveCNode(user.first, prim::kPrimMakeTuple) || IsPrimitiveCNode(user.first, prim::kPrimTupleGetItem) ||
         IsPrimitiveCNode(user.first, prim::kPrimDepend)) &&
        !HasDataUserInGraphKernel(mng->node_users()[user.first], mng)) {
      continue;
    }
    return true;
  }
  return false;
}

bool ReplaceAssignByInplaceAssignInGraphkernel(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  auto todos = TopoSort(func_graph->get_return());
  bool changed = false;
  for (const auto &n : todos) {
    if (!AnfAlgo::CheckPrimitiveType(n, prim::kPrimAssign)) continue;

    // Exclude fake_out is used, this should removed after enabling auto monadization
    if (HasDataUserInGraphKernel(mng->node_users()[n], mng)) continue;

    changed = true;
    auto cnode = n->cast<CNodePtr>();

    AnfNodePtrList inp_inputs = {std::make_shared<ValueNode>(std::make_shared<Primitive>("InplaceAssign")),
                                 cnode->input(1), cnode->input(2), cnode->input(2)};
    auto inp_cnode = func_graph->NewCNode(inp_inputs);
    AnfAlgo::SetNodeAttr("fake_output", MakeValue(true), inp_cnode);
    inp_cnode->set_abstract(cnode->abstract());
    auto kernel_info = std::make_shared<device::KernelInfo>();
    inp_cnode->set_kernel_info(kernel_info);
    std::vector<std::string> inputs_format;
    std::vector<TypeId> inputs_type;
    const auto &inputs = cnode->inputs();
    for (unsigned int i = 1; i < inputs.size(); ++i) {
      auto kernel_with_index = AnfAlgo::VisitKernel(inputs[i], 0);
      auto input_format = AnfAlgo::GetOutputFormat(kernel_with_index.first, kernel_with_index.second);
      inputs_format.push_back(input_format);
      auto input_type = AnfAlgo::GetOutputDeviceDataType(kernel_with_index.first, kernel_with_index.second);
      inputs_type.push_back(input_type);
    }
    inputs_format.push_back(inputs_format[1]);
    inputs_type.push_back(inputs_type[1]);
    std::vector<std::string> output_formats;
    std::vector<TypeId> output_types;
    output_formats.push_back(AnfAlgo::GetOutputFormat(cnode, 0));
    output_types.push_back(AnfAlgo::GetOutputDeviceDataType(cnode, 0));
    auto graph_sel_info = BuildSelectKernelBuildInfo(inputs_format, inputs_type, output_formats, output_types, cnode);
    AnfAlgo::SetSelectKernelBuildInfo(graph_sel_info, inp_cnode.get());
    mng->Replace(cnode, inp_cnode);
  }
  return changed;
}

bool RepalceAssignByInplaceAssign(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  auto todos = TopoSort(func_graph->get_return());

  auto changed = false;
  for (const auto &n : todos) {
    if (!AnfAlgo::IsGraphKernel(n)) continue;

    auto cnode = n->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);

    auto graph_kernel_fg = GetValueNode<FuncGraphPtr>(cnode->input(kAnfPrimitiveIndex));
    MS_EXCEPTION_IF_NULL(graph_kernel_fg);

    changed = ReplaceAssignByInplaceAssignInGraphkernel(graph_kernel_fg) || changed;
  }
  return changed;
}
}  // namespace

bool OptimizeAssign::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(func_graph, true);
    func_graph->set_manager(mng);
  }

  auto res = RepalceOutputByParameter(func_graph);
  if (res) {
    mng->RemoveRoots();
    mng->KeepRoots({func_graph});
  }

  return RepalceAssignByInplaceAssign(func_graph);
}
}  // namespace opt
}  // namespace mindspore
