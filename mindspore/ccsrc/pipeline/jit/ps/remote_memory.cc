/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/ps/remote_memory.h"

#include <utility>
#include <memory>
#include <vector>
#include <set>
#include <regex>
#include "utils/trace_base.h"
#include "utils/anf_utils.h"
#include "ir/core_ops_primitive.h"
#include "pipeline/jit/ps/parse/resolve.h"
#include "pipeline/jit/ps/parse/parse.h"
#include "pipeline/jit/ps/parse/parse_base.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/python_adapter.h"
#include "include/common/debug/anf_ir_dump.h"
#include "mindspore/ops/op_def/structure_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_f.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_p.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_z.h"

namespace mindspore {
namespace remote_memory {
namespace {
struct NodeUserCompare {
  bool operator()(const std::pair<size_t, AnfNodePtr> &lhs, const std::pair<size_t, AnfNodePtr> &rhs) const {
    return lhs.first < rhs.first;
  }
};

using TopoUserList = std::set<std::pair<size_t, AnfNodePtr>, NodeUserCompare>;
using DetachInfo = std::pair<AnfNodePtr, TopoUserList>;
using GradLoadInfo = std::pair<CNodePtr, CNodePtr>;

struct ActivationNodeInfo {
  AnfNodePtr to_remote_node;
  AnfNodePtrList load_nodes{};
  AnfNodePtrList detach_nodes{};
  AnfNodePtrList bprop_user_nodes{};
};

using ActivationNodeInfoList = std::vector<ActivationNodeInfo>;

AnfNodePtr GenerateWrappedCallFgNode(const FuncGraphPtr &wrapped_fg, const FuncGraphPtr &fg,
                                     const AnfNodePtrList &prefetch_elements, const AnfNodePtrList &call_inputs) {
  AnfNodePtrList wrapped_inputs{NewValueNode(fg)};
  // No need to prefetch.
  if (prefetch_elements.empty()) {
    wrapped_inputs.insert(wrapped_inputs.end(), call_inputs.begin(), call_inputs.end());
    return wrapped_fg->NewCNodeInOrder(wrapped_inputs);
  }
  AnfNodePtrList prefetch_results_inputs{NewValueNode(prim::kPrimMakeTuple)};
  for (size_t i = 0; i < prefetch_elements.size(); ++i) {
    auto prefetch_param_node = prefetch_elements[i];
    // todo: Need to add depend node for prefetch.
    // todo: Need to decide whether the remote ops is run synchronously.
    auto prefetch_result = CreateLoadNode(wrapped_fg, prefetch_param_node, NewValueNode(kNone), NewValueNode(false));
    (void)prefetch_results_inputs.emplace_back(prefetch_result);
  }
  auto prefetch_result = wrapped_fg->NewCNodeInOrder(prefetch_results_inputs);
  for (size_t i = 0; i < call_inputs.size(); ++i) {
    auto wrapper_depend_input =
      wrapped_fg->NewCNodeInOrder({NewValueNode(prim::kPrimDepend), call_inputs[i], prefetch_result});
    (void)wrapped_inputs.emplace_back(wrapper_depend_input);
  }
  return wrapped_fg->NewCNodeInOrder(wrapped_inputs);
}

AnfNodePtr GenerateWrapperFgReturnNode(const AnfNodePtr &node, const FuncGraphPtr &fg,
                                       const AnfNodePtrList &detach_nodes, bool update) {
  if (detach_nodes.empty()) {
    return node;
  }
  AnfNodePtr node_after_update = node;
  if (update) {
    // todo: No need to update all parameters? Only requires grad parameters or non-optimizer parameters need.
    AnfNodePtrList update_result_inputs{NewValueNode(prim::kPrimMakeTuple)};
    for (auto detach_node : detach_nodes) {
      auto depend_node = fg->NewCNodeInOrder({NewValueNode(prim::kPrimMakeTuple), node});
      auto update_result = CreateToRemoteNode(fg, detach_node, depend_node, NewValueNode(false));
      (void)update_result_inputs.emplace_back(update_result);
    }
    auto update_result_node = fg->NewCNodeInOrder(update_result_inputs);
    node_after_update = fg->NewCNodeInOrder({NewValueNode(prim::kPrimDepend), node, update_result_node});
  }
  AnfNodePtrList detach_result_inputs{NewValueNode(prim::kPrimMakeTuple)};
  auto depend_node = fg->NewCNodeInOrder({NewValueNode(prim::kPrimMakeTuple), node_after_update});
  for (auto detach_node : detach_nodes) {
    auto detach_result = CreateDetachNode(fg, detach_node, depend_node, NewValueNode(false));
    (void)detach_result_inputs.emplace_back(detach_result);
  }
  auto detach_result_node = fg->NewCNodeInOrder(detach_result_inputs);
  auto wrapper_return_node =
    fg->NewCNodeInOrder({NewValueNode(prim::kPrimDepend), node_after_update, detach_result_node});
  return wrapper_return_node;
}

FuncGraphPtr WrapGraphWithRemoteOps(const FuncGraphPtr &fg, const py::object &prefetch_elements,
                                    const py::object &detach_elements, bool update_detach_elements) {
  MS_EXCEPTION_IF_NULL(fg);
  FuncGraphPtr wrapped_fg = std::make_shared<FuncGraph>();
  if (!py::isinstance<py::tuple>(prefetch_elements) && !py::isinstance<py::list>(prefetch_elements)) {
    MS_LOG(INTERNAL_EXCEPTION) << "prefetch_elements should only be none, tuple or list but got: "
                               << py::str(prefetch_elements);
  }
  auto prefetch_tuple = py::tuple(prefetch_elements);
  parse::Resolver resolver(parse::Parser::GetTopFuncGraph());
  AnfNodePtrList prefetch_list;
  for (size_t i = 0; i < py::len(prefetch_tuple); ++i) {
    auto prefetch_param = resolver.ResolveParameterObj(wrapped_fg, prefetch_tuple[i]);
    (void)prefetch_list.emplace_back(prefetch_param);
  }
  AnfNodePtrList func_graph_call_inputs;
  for (size_t i = 0; i < fg->get_inputs().size(); ++i) {
    (void)func_graph_call_inputs.emplace_back(wrapped_fg->add_parameter());
  }

  if (!py::isinstance<py::tuple>(detach_elements) && !py::isinstance<py::list>(detach_elements)) {
    MS_LOG(INTERNAL_EXCEPTION) << "detach_elements should only be none, tuple or list but got: "
                               << py::str(detach_elements);
  }
  auto detach_tuple = py::tuple(detach_elements);
  AnfNodePtrList detach_list;
  for (size_t i = 0; i < py::len(detach_tuple); ++i) {
    auto detach_param = resolver.ResolveParameterObj(wrapped_fg, detach_tuple[i]);
    (void)detach_list.emplace_back(detach_param);
  }

  auto wrapped_call_node = GenerateWrappedCallFgNode(wrapped_fg, fg, prefetch_list, func_graph_call_inputs);
  auto wrapped_return_node =
    GenerateWrapperFgReturnNode(wrapped_call_node, wrapped_fg, detach_list, update_detach_elements);

  wrapped_fg->set_output(wrapped_return_node);
  return wrapped_fg;
}

bool GetJitEnableRemoteMemoryFromComment(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (node->debug_info() == nullptr) {
    return false;
  }
  const auto &debug_info = trace::GetSourceCodeDebugInfo(node->debug_info());
  const auto &location = debug_info->location();
  if (location == nullptr) {
    MS_LOG(DEBUG) << "Location info is null, node: " << node->DebugString();
    return false;
  }
  const auto &comments = location->comments();
  if (comments.empty()) {
    return false;
  }
  // Only use the last comment.
  const auto &comment = comments.back();
  std::regex regex("^#\\s*@jit.enable_remote_memory\\s*");
  if (std::regex_match(comment, regex)) {
    return true;
  }
  return false;
}

bool IsActivationToRemoteWithWhiteList(const AnfNodePtr &node) {
  if (node->abstract() == nullptr || !node->abstract()->isa<abstract::AbstractTensor>()) {
    return false;
  }
  if (!AnfUtils::IsRealKernel(node)) {
    return false;
  }
  auto prim = GetCNodePrimitive(node);
  if (prim == nullptr) {
    return false;
  }
  if (prim->name() == "MoveTo") {
    return false;
  }
  return true;
//  py::module mod = python_adapter::GetPyModule(parse::PYTHON_MOD_PARSE_MODULE);
//  return python_adapter::CallPyModFn(mod, "is_remote_memory_white_list", py::str(prim->ToString())).cast<bool>();
}

CNodePtrList CollectRemoteActivactionNodes(const FuncGraphPtr &func_graph) {
  const AnfNodePtrList &all_nodes = mindspore::TopoSort(func_graph->get_return(), SuccDeeperSimple);
  CNodePtrList remote_activaction_nodes;
  int count = 0;
  static bool enable_limit_count = (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_LIMIT_COUNT") != "");
  for (auto node : all_nodes) {
    if (enable_limit_count) {
      static int limit_count = std::stoi(common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_LIMIT_COUNT"));
      if (count == limit_count) {
        return remote_activaction_nodes;
      }
    }
    if (!node->isa<CNode>()) {
      continue;
    }
    // todo: need a unified way to change a node need remote action including functional operations.
    // todo: need to get prefetch offset from comment, now prefetch offset is set to 2.
    if (GetJitEnableRemoteMemoryFromComment(node)) {
      (void)remote_activaction_nodes.emplace_back(node->cast<CNodePtr>());
      count++;
      continue;
    }
    if (IsActivationToRemoteWithWhiteList(node)) {
      (void)remote_activaction_nodes.emplace_back(node->cast<CNodePtr>());
      count++;
      continue;
    }
  }
  return remote_activaction_nodes;
}

void ReplaceCNodePrimitiveWithRemoteMemoryAttr(const FuncGraphManagerPtr &mng, const CNodePtrList &nodes) {
  // todo: Replaced primitive should be stored and reused.
  auto tr = mng->Transact();
  constexpr size_t prim_index = 0;
  for (auto node : nodes) {
    auto prim = GetCNodePrimitive(node);
    MS_EXCEPTION_IF_NULL(prim);
    auto new_prim = prim->Clone();
    new_prim->set_attr(kRemoteActivationAttr, MakeValue(true));
    tr.SetEdge(node, prim_index, NewValueNode(new_prim));
  }
  tr.Commit();
}

AnfNodePtrList CollectForwardToRemoteNode(const FuncGraphPtr &func_graph) {
  const AnfNodePtrList &all_nodes = mindspore::TopoSort(func_graph->get_return(), SuccDeeperSimple);
  AnfNodePtrList ret;
  for (const auto &node : all_nodes) {
    if (!IsToRemoteNode(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
      continue;
    }
    (void)ret.emplace_back(cnode);
  }
  return ret;
}

ActivationNodeInfoList CollectUselessActivationRemoteMemoryNodesInfo(const FuncGraphManagerPtr &mng,
                                                                     const FuncGraphPtr &func_graph) {
  ActivationNodeInfoList ret;
  int count = 0;
  const AnfNodePtrList &all_nodes = mindspore::TopoSort(func_graph->get_return(), SuccDeeperSimple);
  for (const auto &node : all_nodes) {
    // todo: need to check if the to remote node is from activation.
    if (!IsToRemoteNode(node)) {
      continue;
    }
    count++;
    AnfNodePtrList load_nodes{};
    AnfNodePtrList detach_nodes{};
    AnfNodePtrList bprop_user{};
    for (const auto &user : mng->node_users()[node]) {
      auto node = user.first;
      MS_EXCEPTION_IF_NULL(node);
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      if (IsLoadNode(cnode)) {
        (void)load_nodes.emplace_back(node);
        continue;
      }
      if (IsDetachNode(cnode)) {
        (void)detach_nodes.emplace_back(node);
        continue;
      }
      if (!cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
        continue;
      }
      (void)bprop_user.emplace_back(node);
    }
    if (!bprop_user.empty()) {
      continue;
    }
    auto cur_activation_info =
      ActivationNodeInfo{node, std::move(load_nodes), std::move(detach_nodes), std::move(bprop_user)};
    (void)ret.emplace_back(cur_activation_info);
  }
  MS_LOG(ERROR) << "Total to_remote activation node size: " << std::to_string(count);
  return ret;
}

void EraseLoadOrDetachNode(const FuncGraphManagerPtr &mng, const AnfNodePtr &node, FuncGraphTransaction *tr) {
  auto node_users = mng->node_users()[node];
  for (const auto &user : node_users) {
    auto user_node = user.first;
    MS_EXCEPTION_IF_NULL(user_node);
    if (!IsPrimitiveCNode(user_node, prim::kPrimDepend)) {
      MS_LOG(EXCEPTION) << "Unexcepted user_node: " << user_node->DebugString();
    }
    auto user_cnode = user_node->cast<CNodePtr>();
    constexpr size_t depend_index = 2;
    if (user_cnode->input(depend_index) != node) {
      MS_LOG(EXCEPTION) << "Unexcepted depend index for user node: " << user_node->DebugString();
    }
    constexpr size_t data_index = 1;
    tr->Replace(user_cnode, user_cnode->input(data_index));
  }
}

void EraseBpropUserNode(const FuncGraphManagerPtr &mng, const AnfNodePtr &node, FuncGraphTransaction *tr) {
  auto node_users = mng->node_users()[node];
  // todo: why have multiple users?
  if (node_users.size() != 1) {
    MS_LOG(ERROR) << "Unexpected node users size: " << node_users.size();
  }
  for (const auto &user : node_users) {
    auto user_node = user.first;
    MS_EXCEPTION_IF_NULL(user_node);
    if (!IsPrimitiveCNode(user_node, prim::kPrimMakeTuple)) {
      MS_LOG(ERROR) << "Unexcepted user_node: " << user_node->DebugString();
      continue;
    }
    auto user_cnode = user_node->cast<CNodePtr>();
    size_t user_index = user.second;
    auto user_cnode_abs = user_cnode->abstract();
    MS_EXCEPTION_IF_NULL(user_cnode_abs);
    auto user_cnode_tuple_abs = user_cnode_abs->cast<abstract::AbstractTuplePtr>();
    MS_EXCEPTION_IF_CHECK_FAIL(user_cnode_tuple_abs->size() + 1 == user_cnode->inputs().size(), "Size not match");

    AnfNodePtrList new_tuple_inputs{user_cnode->input(0)};
    AbstractBasePtrList new_tuple_element_abs;
    for (size_t i = 0; i < user_cnode_tuple_abs->size(); ++i) {
      if (i + 1 == user_index) {
        continue;
      }
      (void)new_tuple_inputs.emplace_back(user_cnode->input(i + 1));
      (void)new_tuple_element_abs.emplace_back(user_cnode_tuple_abs->elements()[i]);
    }
    auto fg = user_cnode->func_graph();
    MS_EXCEPTION_IF_NULL(fg);
    auto new_tuple_node = fg->NewCNode(new_tuple_inputs);
    auto new_tuple_abs = std::make_shared<abstract::AbstractTuple>(new_tuple_element_abs);
    new_tuple_node->set_abstract(new_tuple_abs);
    tr->Replace(user_cnode, new_tuple_node);
  }
}

void EraseUselessActivationRemoteMemoryNode(const FuncGraphManagerPtr &mng, const ActivationNodeInfo &info) {
  auto tr = mng->Transact();
  const auto &load_nodes = info.load_nodes;
  for (const auto &load_node : load_nodes) {
    EraseLoadOrDetachNode(mng, load_node, &tr);
  }
  const auto &detach_nodes = info.detach_nodes;
  for (const auto &detach_node : detach_nodes) {
    EraseLoadOrDetachNode(mng, detach_node, &tr);
  }
  const auto &bprop_user_nodes = info.bprop_user_nodes;
  for (const auto &bprop_user_node: bprop_user_nodes) {
    EraseBpropUserNode(mng, bprop_user_node, &tr);
  }
  tr.Commit();
  const auto &to_remote_node = info.to_remote_node;
  auto to_remote_cnode = to_remote_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(to_remote_cnode);
  constexpr size_t data_index = 1;
  mng->Replace(to_remote_cnode, to_remote_cnode->input(data_index));
}

std::vector<std::pair<AnfNodePtr, size_t>> CollectToRemoteForwardUserInfo(const FuncGraphManagerPtr &mng,
                                                                          const AnfNodePtr& data_node) {
  std::vector<std::pair<AnfNodePtr, size_t>> ret;
  const auto &node_users = mng->node_users()[data_node];
  for (const auto &node_user : node_users) {
    auto node = node_user.first;
    auto cnode = node->cast_ptr<CNode>();
    if (cnode == nullptr || cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
      continue;
    }
    (void)ret.emplace_back(node_user);
  }
  return ret;
}
}  // namespace

bool EnableRemoteMemory() {
  static const bool enable_remote_connection =
    (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1") || (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2");
  return enable_remote_connection;
}

bool IsRemoteMemoryNode(const AnfNodePtr &node) {
  return IsLoadNode(node) || IsToRemoteNode(node) || IsDetachNode(node) || IsGradLoadNode(node);
}

bool IsLoadNode(const AnfNodePtr &node) {
  return IsOneOfPrimitiveCNode(node, {prim::kPrimPrefetch, prim::kPrimCopyToDevice});
}

bool IsToRemoteNode(const AnfNodePtr &node) {
  return IsOneOfPrimitiveCNode(node, {prim::kPrimToRemote, prim::kPrimCopyToRemote});
}

bool IsDetachNode(const AnfNodePtr &node) {
  return IsOneOfPrimitiveCNode(node, {prim::kPrimDetach, prim::kPrimFreeDevice});
}

bool IsGradLoadNode(const AnfNodePtr &node) {
  return IsOneOfPrimitiveCNode(node, {prim::kPrimGradLoad, prim::kPrimGradientToDevice});
}

CNodePtr CreateToRemoteNode(const FuncGraphPtr &fg, const AnfNodePtr &data_node, const AnfNodePtr &depend_node,
                            const AnfNodePtr &sync) {
  MS_EXCEPTION_IF_NULL(fg);
  PrimitivePtr prim = nullptr;
  if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1") {
    prim = prim::kPrimToRemote;
  } else if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2") {
    prim = prim::kPrimCopyToRemote;
  }
  MS_EXCEPTION_IF_NULL(prim);
  return fg->NewCNodeInOrder({NewValueNode(prim), data_node, depend_node, sync});
}

CNodePtr CreateLoadNode(const FuncGraphPtr &fg, const AnfNodePtr &data_node, const AnfNodePtr &depend_node,
                        const AnfNodePtr &sync) {
  MS_EXCEPTION_IF_NULL(fg);
  PrimitivePtr prim = nullptr;
  if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1") {
    prim = prim::kPrimPrefetch;
  } else if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2") {
    prim = prim::kPrimCopyToDevice;
  }
  MS_EXCEPTION_IF_NULL(prim);
  return fg->NewCNodeInOrder({NewValueNode(prim), data_node, depend_node, sync});
}

CNodePtr CreateDetachNode(const FuncGraphPtr &fg, const AnfNodePtr &data_node, const AnfNodePtr &depend_node,
                          const AnfNodePtr &sync) {
  MS_EXCEPTION_IF_NULL(fg);
  PrimitivePtr prim = nullptr;
  if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1") {
    prim = prim::kPrimDetach;
  } else if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2") {
    prim = prim::kPrimFreeDevice;
  }
  MS_EXCEPTION_IF_NULL(prim);
  return fg->NewCNodeInOrder({NewValueNode(prim), data_node, depend_node, sync});
}

CNodePtr CreateGradLoadNode(const FuncGraphPtr &fg, const AnfNodePtr &position_node, const AnfNodePtr &data_node,
                            const AnfNodePtr &depend_node, const AnfNodePtr &sync) {
  MS_EXCEPTION_IF_NULL(fg);
  PrimitivePtr prim = nullptr;
  if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1") {
    prim = prim::kPrimGradLoad;
  } else if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2") {
    prim = prim::kPrimGradientToDevice;
  }
  MS_EXCEPTION_IF_NULL(prim);
  return fg->NewCNodeInOrder({NewValueNode(prim), position_node, data_node, depend_node, sync});
}

bool IsEnableGradOffload(const py::object &obj) {
  if (!py::hasattr(obj, kEnableGradOffloadAttr)) {
    return false;
  }
  return py::getattr(obj, kEnableGradOffloadAttr).cast<bool>();
}

void SetEnableGradOffloadToAbstract(const AbstractBasePtr &abs) {
  abs->set_user_data<bool>(kEnableGradOffloadAttr, std::make_shared<bool>(true));
}

bool IsEnableGradOffloadAbstract(const AbstractBasePtr &abs) {
  if (!abs->has_user_data(kEnableGradOffloadAttr)) {
    return false;
  }
  return *(abs->user_data<bool>(kEnableGradOffloadAttr));
}

CNodePtr ActivationToRemote(const FuncGraphPtr &fprop, const AnfNodePtr &activaction) {
  return CreateToRemoteNode(fprop, activaction, NewValueNode(kNone), NewValueNode(false));
}

void InsertPrefetchForLoad(const FuncGraphManagerPtr &mng, const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto tr = mng->Transact();
  constexpr size_t load_ref_index = 1;
  constexpr size_t load_monad_index = 2;
  const AnfNodePtrList &all_nodes = mindspore::TopoSort(func_graph->get_return(), SuccDeeperSimple);
  for (auto node : all_nodes) {
    if (!IsLoadNode(node)) {
      continue;
    }
    auto cnode = node->cast_ptr<CNode>();
    auto cur_fg = cnode->func_graph();
    MS_EXCEPTION_IF_NULL(cur_fg);
    auto ref_input = cnode->input(load_ref_index);
    auto monad_input = cnode->input(load_monad_index);
    auto prefetch_node = CreateLoadNode(cur_fg, ref_input, monad_input, NewValueNode(false));
    AnfNodePtrList update_input{NewValueNode(prim::kPrimUpdateState), NewValueNode(kUMonad), prefetch_node};
    auto update_node = cur_fg->NewCNode(update_input);
    (void)tr.SetEdge(node, load_monad_index, update_node);
  }
  tr.Commit();
}

FuncGraphPtr GenerateMultitypeFGWithRemoteOps(const FuncGraphPtr &func_graph, const TypePtrList &types) {
  MS_EXCEPTION_IF_NULL(func_graph);
  size_t input_size = func_graph->get_inputs().size();
  if (input_size + 1 != types.size()) {
    MS_LOG(INTERNAL_EXCEPTION) << "Size not matched, graph input size is: " << std::to_string(input_size)
                               << ", types size is: " << types.size();
  }
  auto wrapped_fg = std::make_shared<FuncGraph>();
  AnfNodePtrList detach_list;
  for (size_t i = 0; i < input_size; ++i) {
    auto cur_input = wrapped_fg->add_parameter();
    MS_EXCEPTION_IF_NULL(types[i]);
    if (types[i]->isa<TensorType>()) {
      (void)detach_list.emplace_back(cur_input);
    }
  }
  auto prefetch_type = types.back();
  MS_EXCEPTION_IF_NULL(prefetch_type);
  auto prefetch_tuple_type = prefetch_type->cast<TuplePtr>();
  MS_EXCEPTION_IF_NULL(prefetch_tuple_type);
  auto prefetch_size = prefetch_tuple_type->elements().size();
  auto prefetch_input = wrapped_fg->add_parameter();
  AnfNodePtrList prefetch_list;
  for (size_t i = 0; i < prefetch_size; ++i) {
    auto cur_detach_element =
      wrapped_fg->NewCNode({NewValueNode(prim::kPrimTupleGetItem), prefetch_input, NewValueNode(int64_t(i))});
    (void)prefetch_list.emplace_back(cur_detach_element);
  }
  MS_EXCEPTION_IF_CHECK_FAIL((func_graph->get_inputs().size() + 1) == wrapped_fg->get_inputs().size(),
                             "size not matched");
  AnfNodePtrList func_graph_call_inputs;
  for (size_t i = 0; i < wrapped_fg->get_inputs().size() - 1; ++i) {
    (void)func_graph_call_inputs.emplace_back(wrapped_fg->get_inputs()[i]);
  }
  auto call_node = GenerateWrappedCallFgNode(wrapped_fg, func_graph, prefetch_list, func_graph_call_inputs);
  auto return_node = GenerateWrapperFgReturnNode(call_node, wrapped_fg, detach_list, true);
  wrapped_fg->set_output(return_node);
  return wrapped_fg;
}

void AddRemoteOpsToGraphs(const FuncGraphManagerPtr &mng, const FuncGraphPtr &func_graph) {
  auto tr = mng->Transact();
  const AnfNodePtrList &all_nodes = mindspore::TopoSort(func_graph->get_return(), SuccDeeperSimple);
  for (auto node : all_nodes) {
    if (!node->isa<CNode>()) {
      continue;
    }
    constexpr size_t prim_index = 0;
    constexpr auto remote_memory_info = "remote_memory_info";
    auto cnode = node->cast_ptr<CNode>();
    auto prim_fg = GetValueNode<FuncGraphPtr>(cnode->input(prim_index));
    if (prim_fg == nullptr) {
      continue;
    }
    if (!prim_fg->has_attr(remote_memory_info)) {
      continue;
    }
    MS_LOG(INFO) << "Wrap remote ops for function graph: " << prim_fg->ToString();
    auto remote_memory_info_obj = prim_fg->get_attr(remote_memory_info)->cast<parse::PyObjectWrapperPtr>()->obj();
    auto prefetch_list = py::getattr(remote_memory_info_obj, "prefetch");
    auto detach_list = py::getattr(remote_memory_info_obj, "detach");
    auto new_prim_fg = WrapGraphWithRemoteOps(prim_fg, prefetch_list, detach_list, false);
    tr.SetEdge(node, prim_index, NewValueNode(new_prim_fg));
  }
  tr.Commit();
}

bool InsertActivactionRemoteOpsForGraph(const FuncGraphManagerPtr &mng, const FuncGraphPtr &func_graph) {
  const AnfNodePtrList &all_nodes = mindspore::TopoSort(func_graph->get_return(), SuccDeeperSimple);
  const auto &remote_activation_nodes = CollectRemoteActivactionNodes(func_graph);
  if (remote_activation_nodes.empty()) {
    return false;
  }
  MS_LOG(ERROR) << "remote_activation_nodes size: " << remote_activation_nodes.size();
  ReplaceCNodePrimitiveWithRemoteMemoryAttr(mng, remote_activation_nodes);
  return true;
}

// From:
// x2 = ToRemote(x1)
// op(x2)
// To:
// x2 = ToRemote(x1)
// x3 = Depend(x1, x2)
// op(x3)
// Do not replace remote load user node.
std::vector<AnfNodePtrList> ReplaceForwardToRemoteUserNode(const FuncGraphManagerPtr &mng, const FuncGraphPtr &func_graph) {
  const bool enable_remote_connection = common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2";
  if (!enable_remote_connection) {
    return {};
  }
  MS_LOG(INFO) << "Start activation connection for remote.";
  const auto &forward_to_remote_nodes = CollectForwardToRemoteNode(func_graph);
  constexpr size_t data_index = 1;
  std::vector<AnfNodePtrList> total_forward_users;
  for (const auto &to_remote_node : forward_to_remote_nodes) {
    auto tr = mng->Transact();
    const auto &to_remote_users = CollectToRemoteForwardUserInfo(mng, to_remote_node);
    auto to_remote_cnode = to_remote_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(to_remote_cnode);
    auto fg = to_remote_cnode->func_graph();
    MS_EXCEPTION_IF_NULL(fg);
    auto data_node = to_remote_cnode->input(data_index);
    auto new_data_node = fg->NewCNode({NewValueNode(prim::kPrimDepend), data_node, to_remote_cnode});
    new_data_node->set_abstract(data_node->abstract());
    AnfNodePtrList cur_forward_users;
    for (const auto &to_remote_user : to_remote_users) {
      if (to_remote_user.first == to_remote_cnode) {
        continue;
      }
      if (IsLoadNode(to_remote_user.first)) {
        continue;
      }
      (void)cur_forward_users.emplace_back(to_remote_user.first);
      tr.SetEdge(to_remote_user.first, to_remote_user.second, new_data_node);
    }
    (void)total_forward_users.emplace_back(cur_forward_users);
    tr.Commit();
  }
  return total_forward_users;
}

void EraseUselessActivationRemoteMemoryNodes(const FuncGraphManagerPtr &mng, const FuncGraphPtr &func_graph) {
  if (!EnableRemoteMemory()) {
    return;
  }
  MS_LOG(ERROR) << "Start to remove useless activation remote memory nodes.";
  const auto &node_infos = CollectUselessActivationRemoteMemoryNodesInfo(mng, func_graph);
  MS_LOG(ERROR) << "Useless activation remote memory nodes size: " << node_infos.size();
  for (const auto &node_info : node_infos) {
    EraseUselessActivationRemoteMemoryNode(mng, node_info);
  }
  return;
}

void AddLoadNodeForActivationNode(const FuncGraphManagerPtr &mng, const FuncGraphPtr &func_graph,
                                  const std::vector<AnfNodePtrList> &total_forward_users) {
  const bool enable_remote_connection = common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "2";
  if (!enable_remote_connection) {
    return;
  }
  MS_LOG(INFO) << "Start to add loss load node.";
  const auto &forward_to_remote_nodes = CollectForwardToRemoteNode(func_graph);
  MS_LOG(INFO) << "forward_to_remote_nodes size: " << forward_to_remote_nodes.size();
  if (forward_to_remote_nodes.empty()) {
    MS_LOG(INFO) << "No forward_to_remote_nodes, no need to connect.";
    return;
  }
  auto tr = mng->Transact();
  int count = 0;
  for (const auto &to_remote_node : forward_to_remote_nodes) {
    const auto &node_users = mng->node_users()[to_remote_node];
    std::vector<std::pair<AnfNodePtr, int>> replace_users;
    for (const auto &node_user : node_users) {
      auto cur_node = node_user.first;
      auto cur_cnode = cur_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cur_cnode);
      if (!cur_cnode->HasPrimalAttr(kPrimalAttrForwardNodeName)) {
        continue;
      }
      (void)replace_users.emplace_back(node_user);
    }
    auto cur_fg = to_remote_node->cast<CNodePtr>()->func_graph();
    MS_EXCEPTION_IF_NULL(cur_fg);
    const auto &cur_forward_users = total_forward_users[count];
    AnfNodePtrList depend_nodes_input{NewValueNode(prim::kPrimMakeTuple)};
    AbstractBasePtrList elements_abstract;
    for (const auto &user : cur_forward_users) {
      (void)depend_nodes_input.emplace_back(user);
      (void)elements_abstract.emplace_back(user->abstract());
    }
    auto all_forward_user = cur_fg->NewCNode(depend_nodes_input);
    auto all_forward_user_abstract = std::make_shared<abstract::AbstractTuple>(elements_abstract);
    all_forward_user->set_abstract(all_forward_user_abstract);
    auto depend_node = cur_fg->NewCNode({NewValueNode(prim::kPrimDepend), NewValueNode(true), all_forward_user});
    depend_node->set_abstract(std::make_shared<abstract::AbstractScalar>(true));
    auto sync_node = NewValueNode(false);
    sync_node->set_abstract(std::make_shared<abstract::AbstractScalar>(false));
    auto load_node = CreateLoadNode(cur_fg, to_remote_node, depend_node, sync_node);
    load_node->set_abstract(to_remote_node->abstract());
    for (const auto replace_user : replace_users) {
      tr.SetEdge(replace_user.first, replace_user.second, load_node);
    }
    count++;
  }
  tr.Commit();
  DumpIR("after_add_loss_nodes.ir", func_graph);
}
}  // namespace remote_memory
}  // namespace mindspore
