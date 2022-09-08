/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/insert_depend_by_dependency.h"
#include <memory>
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

namespace mindspore {
namespace opt {
bool InsertDependByDependency::InsertDepend(const FuncGraphPtr &graph, const AnfNodePtr &depend_from_node,
                                            const AnfNodePtr &depend_to_node) const {
  MS_EXCEPTION_IF_NULL(depend_to_node);
  auto depend_to_cnode = depend_to_node->cast<CNodePtr>();
  if (depend_to_cnode->size() <= 1) {
    MS_LOG(WARNING) << "The input size of depend-to node " << depend_to_node->fullname_with_scope()
                    << " is 0, skip insert depend.";
    return false;
  }
  auto depend_to_input = depend_to_cnode->input(1);
  MS_EXCEPTION_IF_NULL(depend_to_input);
  AnfNodePtrList depend_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())), depend_to_input,
                                  depend_from_node};
  auto depend = graph->NewCNode(depend_inputs);
  depend->set_abstract(depend_to_input->abstract());
  depend->set_scope(depend_to_node->scope());

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->SetEdge(depend_to_node, 1, depend);
  return true;
}

std::vector<std::pair<std::string, size_t>> InsertDependByDependency::MakeDependency(
  const FuncGraphPtr &graph, const AnfNodePtr &node,
  const std::vector<std::pair<std::string, size_t>> &dependency) const {
  std::vector<std::pair<std::string, size_t>> thread_dependency{};
  for (const auto &[node_name_in_lib, depend_to_slice_idx] : dependency) {
    MS_LOG(DEBUG) << "Start to insert depend for depend-from node " << node->fullname_with_scope()
                  << ", and depend-to orig node " << node_name_in_lib << " with slice index " << depend_to_slice_idx;
    auto depend_to_orig_node = knowledge_lib_->GetNodeByLibName(node_name_in_lib);
    if (depend_to_orig_node == nullptr ||
        node_slice_info_map_.find(depend_to_orig_node) == node_slice_info_map_.end()) {
      MS_LOG(WARNING) << "Can not find depend-to orig node " << node_name_in_lib << " in dependencies of node "
                      << node->fullname_with_scope() << ", skip insert depend.";
      continue;
    }
    MS_EXCEPTION_IF_NULL(node_slice_info_map_.at(depend_to_orig_node));
    auto depend_to_slice_nodes = node_slice_info_map_.at(depend_to_orig_node)->slice_nodes();
    if (depend_to_slice_idx >= depend_to_slice_nodes.size()) {
      MS_LOG(WARNING) << "The slice index [" << depend_to_slice_idx << "] of depend-to orig node " << node_name_in_lib
                      << " is out-of-range while slice size is " << depend_to_slice_nodes.size()
                      << ", skip insert depend.";
      continue;
    }
    auto depend_to_node = depend_to_slice_nodes[depend_to_slice_idx];
    if (InsertDepend(graph, node, depend_to_node)) {
      thread_dependency.emplace_back(depend_to_orig_node->fullname_with_scope(), depend_to_slice_idx);
    }
  }
  return thread_dependency;
}

const BaseRef InsertDependByDependency::DefinePattern() const {
  VarPtr V = std::make_shared<Var>();
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({V, Xs});
}

const AnfNodePtr InsertDependByDependency::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                   const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(knowledge_lib_);
  ThreadSliceInfo slice_info;
  if (!GetThreadSliceInfoFromNode(node, &slice_info)) {
    return nullptr;
  }
  if (slice_info.dependencies.empty() || slice_info.dependencies[0].empty()) {
    return nullptr;
  }

  const auto &dependency = slice_info.dependencies[0];
  auto thread_dependency = MakeDependency(graph, node, dependency);
  slice_info.dependencies.clear();
  slice_info.dependencies.push_back(thread_dependency);
  SetThreadSliceInfoToNode(node, slice_info);
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
