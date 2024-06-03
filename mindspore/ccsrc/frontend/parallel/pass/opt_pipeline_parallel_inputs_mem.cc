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

#include "frontend/parallel/pass/opt_pipeline_parallel_inputs_mem.h"
#include <memory>
#include "mindspore/core/ops/other_ops.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/structure_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/pass/pass_utils.h"
#include "frontend/parallel/step_parallel.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace parallel {
namespace {
// TODO: Extract StridedSliceNode below TupleGetItem
std::vector<CNodePtrList> ExtractStridedSliceListInOrder(const AnfNodePtr &all_gather_cnode) {
  auto func_graph = all_gather_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &all_gather_node_users = manager->node_users()[all_gather_cnode];
  std::vector<CNodePtrList> cnodes_list;
  for (auto node_user : all_gather_node_users) {
    auto next_cnode = node_user.first->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(next_cnode);
    CNodePtrList cnode_list;
    if (IsPrimitiveCNode(next_cnode, prim::kPrimDepend)) {
      cnode_list.push_back(next_cnode);
      auto tmp_node_users = manager->node_users()[next_cnode];
      if (tmp_node_users.size() != 1) {
        MS_LOG(EXCEPTION) << "The node users of " << next_cnode->DebugString() << " must be 1, but the user size is "
                          << tmp_node_users.size();
      }
      next_cnode = tmp_node_users.front().first->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(next_cnode);
    }
    if (IsPrimitiveCNode(next_cnode, prim::kPrimStridedSlice)) {
      cnode_list.push_back(next_cnode);
    } else {
      MS_LOG(EXCEPTION) << "Cannot find StridedSlice below allgather_cnode";
    }
    cnodes_list.push_back(cnode_list);
  }
  std::sort(cnodes_list.begin(), cnodes_list.end(),
            [](const CNodePtrList &cnode_list1, const CNodePtrList &cnode_list2) {
              auto micro1 = GetValue<int64_t>(cnode_list1.back()->GetPrimalAttr(kAttrMicro));
              auto micro2 = GetValue<int64_t>(cnode_list2.back()->GetPrimalAttr(kAttrMicro));
              return micro1 < micro2;
            });
  MS_LOG(INFO) << "Found " << cnodes_list.size() << " StridedSlice node below "
               << all_gather_cnode->fullname_with_scope();
  return cnodes_list;
}

AbstractBasePtrList CreateAbstractForShape(const std::vector<int64_t> &shape) {
  AbstractBasePtrList ret;
  (void)std::transform(shape.begin(), shape.end(), std::back_inserter(ret),
                       [](int64_t v) { return abstract::FromValue(v); });
  return ret;
}

CNodePtr ConstructStrideSliceCNode(const CNodePtr &input_cnode, int64_t axis, int64_t slice_num, int64_t index) {
  MS_EXCEPTION_IF_NULL(input_cnode);
  auto func_graph = input_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto input_shape = common::AnfAlgo::GetOutputInferShape(input_cnode, kIndex0);
  auto dims = input_shape.size();
  auto interval = input_shape[axis] / slice_num;
  std::vector<int64_t> begin = input_shape;
  begin[axis] = interval * index;
  std::vector<int64_t> end = input_shape;
  end[axis] = interval * (index + 1);
  std::vector<int64_t> strides(dims, 1);
  auto begin_value_node = NewValueNode(MakeValue(begin));
  begin_value_node->set_abstract(std::make_shared<abstract::AbstractTuple>(CreateAbstractForShape(begin)));
  auto end_value_node = NewValueNode(MakeValue(end));
  end_value_node->set_abstract(std::make_shared<abstract::AbstractTuple>(CreateAbstractForShape(end)));
  auto strides_value_node = NewValueNode(MakeValue(strides));
  strides_value_node->set_abstract(std::make_shared<abstract::AbstractTuple>(CreateAbstractForShape(strides)));

  int64_t value = 0;
  auto begin_mask_value_node = NewValueNode(MakeValue(value));
  begin_mask_value_node->set_abstract(abstract::FromValue(value));
  auto end_mask_value_node = NewValueNode(MakeValue(value));
  end_mask_value_node->set_abstract(abstract::FromValue(value));
  auto ellipsis_mask_value_node = NewValueNode(MakeValue(value));
  ellipsis_mask_value_node->set_abstract(abstract::FromValue(value));
  auto new_axis_mask_value_node = NewValueNode(MakeValue(value));
  new_axis_mask_value_node->set_abstract(abstract::FromValue(value));
  auto shrink_axis_mask_value_node = NewValueNode(MakeValue(value));
  shrink_axis_mask_value_node->set_abstract(abstract::FromValue(value));
  auto slice_cnode =
    func_graph->NewCNode({NewValueNode(prim::kPrimStridedSlice->Clone()), input_cnode, begin_value_node, end_value_node,
                          strides_value_node, begin_mask_value_node, end_mask_value_node, ellipsis_mask_value_node,
                          new_axis_mask_value_node, shrink_axis_mask_value_node});
  auto slice_shape = input_shape;
  slice_shape[axis] /= slice_num;
  auto slice_shape_abstract = std::make_shared<abstract::Shape>(slice_shape);
  auto dtype = common::AnfAlgo::GetOutputInferDataType(input_cnode, kIndex0);
  common::AnfAlgo::SetOutputTypeAndDetailShape({dtype}, {slice_shape_abstract}, slice_cnode.get());
  return slice_cnode;
}

CNodePtrList ConstructGroupSliceListForInput(const CNodePtr &tuple_get_item_cnode, int64_t axis, int64_t group_num) {
  auto func_graph = tuple_get_item_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto input_abstract = tuple_get_item_cnode->abstract();
  CNodePtrList strided_slice_cnode_list;
  for (int64_t i = 0; i < group_num; ++i) {
    auto strided_slice_cnode = ConstructStrideSliceCNode(tuple_get_item_cnode, axis, group_num, i);
    strided_slice_cnode_list.push_back(strided_slice_cnode);
  }
  return strided_slice_cnode_list;
}

CNodePtrList ConstructAllGatherListForGroupStridedSliceList(const CNodePtr &origin_all_gather_cnode,
                                                            const CNodePtrList &slice_cnode_list) {
  MS_EXCEPTION_IF_NULL(origin_all_gather_cnode);
  auto func_graph = origin_all_gather_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  CNodePtrList all_gather_cnode_list;
  auto all_gather_prim = GetCNodePrimitive(origin_all_gather_cnode);
  auto group_size = GetValue<int64_t>(GetAttrsFromAnfNode(origin_all_gather_cnode, kAttrRankSize));
  for (const auto &slice_cnode : slice_cnode_list) {
    auto all_gather_cnode = func_graph->NewCNode({NewValueNode(all_gather_prim->Clone()), slice_cnode});
    auto all_gather_shape = common::AnfAlgo::GetOutputInferShape(slice_cnode, kIndex0);
    all_gather_shape[0] *= group_size;
    auto all_gather_shape_abstract = std::make_shared<abstract::Shape>(all_gather_shape);
    auto dtype = common::AnfAlgo::GetOutputInferDataType(slice_cnode, kIndex0);
    common::AnfAlgo::SetOutputTypeAndDetailShape({dtype}, {all_gather_shape_abstract}, all_gather_cnode.get());
    all_gather_cnode_list.push_back(all_gather_cnode);
  }
  return all_gather_cnode_list;
}

void OptimizePeakMemoryForInput(const CNodePtr &tuple_get_item_cnode) {
  auto func_graph = tuple_get_item_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto all_gather_cnode = manager->node_users()[tuple_get_item_cnode].front().first->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(all_gather_cnode);
  auto all_gather_prim = GetCNodePrimitive(all_gather_cnode);
  MS_EXCEPTION_IF_NULL(all_gather_prim);

  auto strided_slice_cnodes_list = ExtractStridedSliceListInOrder(all_gather_cnode);
  auto group_size = GetValue<int64_t>(all_gather_prim->GetAttr(kAttrRankSize));
  auto micro_size = SizeToLong(strided_slice_cnodes_list.size());
  if (micro_size <= group_size || micro_size % group_size != 0) {
    MS_LOG(INFO) << "micro_size(" << micro_size << ") and comm_group_size(" << group_size
                 << "). Skip the optimization.";
    return;
  }

  Shape sample_shape = common::AnfAlgo::GetOutputInferShape(strided_slice_cnodes_list.at(0).back(), kIndex0);
  auto batch_axis = 0;
  auto group_slice_list = ConstructGroupSliceListForInput(tuple_get_item_cnode, batch_axis, micro_size / group_size);
  auto all_gather_list = ConstructAllGatherListForGroupStridedSliceList(all_gather_cnode, group_slice_list);

  auto group_num = micro_size / group_size;
  CNodePtr pre_slice_cnode = nullptr;
  for (int64_t group_id = 0; group_id < group_num; ++group_id) {
    // Insert depend node between cur_group_all_gather_node and ahead group last slice node
    auto cur_group_all_gather_cnode = all_gather_list.at(group_id);
    if (pre_slice_cnode != nullptr) {
      (void)InsertDependCNodeAndSetAbstract(pre_slice_cnode, cur_group_all_gather_cnode->input(kIndex1));
    }
    for (int64_t j = 0; j < group_size; ++j) {
      auto micro = group_id * group_size + j;
      auto cur_micro_slice_cnode_list = strided_slice_cnodes_list.at(micro);
      auto tmp_slice_cnode = ConstructStrideSliceCNode(cur_group_all_gather_cnode, batch_axis, group_size, j);
      manager->SetEdge(cur_micro_slice_cnode_list.front(), kIndex1, cur_group_all_gather_cnode);
      manager->SetEdge(cur_micro_slice_cnode_list.back(), kIndex2, tmp_slice_cnode->input(kIndex2));  // begin
      manager->SetEdge(cur_micro_slice_cnode_list.back(), kIndex3, tmp_slice_cnode->input(kIndex3));  // end
      //  cur_micro_slice_cnode_list.back()->set_abstract(tmp_slice_cnode->abstract());
      if (IsPrimitiveCNode(cur_micro_slice_cnode_list.front(), prim::kPrimDepend)) {
        cur_micro_slice_cnode_list.front()->set_abstract(cur_group_all_gather_cnode->abstract());
      }
      pre_slice_cnode = cur_micro_slice_cnode_list.back();
      MS_LOG(INFO) << "===llb_debug===solve micro " << micro << " done.";
    }
  }
  // Insert depend node for GroupAllGather
  return;
}
}  // namespace
void OptPipelineParallelInputsMemory(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    MS_LOG(INFO) << "parallel::g_device_manager is not initialized.";
    return;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto is_enable = (common::GetEnv("MS_ENABLE_PP_OPT") == "1");
  if (!is_enable) {
    MS_LOG(WARNING) << "Disable OptPipelineParallelInputsMemory.";
    return;
  }
  MS_LOG(WARNING) << "Step in pass OptPipelineParallelInputsMemory";
  const auto cell_reuse = ms_context->CellReuseLevel() != CellReuseLevel::kNoCellReuse;
  if (!cell_reuse) {
    MS_LOG(WARNING) << "Currently, opt pipeline parallel inputs memory only support in lazy_line mode.";
    return;
  }
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  CNodePtr get_next_cnode = nullptr;
  for (const auto &each_graph : manager->func_graphs()) {
    const auto &node_list = DeepScopedGraphSearch(each_graph->get_return());
    auto iter = node_list.begin();
    while (iter != node_list.end() && !IsPrimitiveCNode(*iter, prim::kPrimGetNext)) {
      ++iter;
    }
    if (iter != node_list.end()) {
      get_next_cnode = (*iter)->cast<CNodePtr>();
      break;
    }
  }

  if (get_next_cnode == nullptr) {
    MS_LOG(INFO) << "Cannot find GetNext cnode, skip it.";
    return;
  }

  auto get_next_cnode_users = manager->node_users()[get_next_cnode];
  // Match GetNext->TupleGetItem->AllGather->StridedSlice
  for (auto node_user : get_next_cnode_users) {
    if (IsPrimitiveCNode(node_user.first, prim::kPrimTupleGetItem)) {
      auto tuple_get_item_cnode = node_user.first->cast<CNodePtr>();
      auto tuple_get_item_node_users = manager->node_users()[tuple_get_item_cnode];
      // Get AllGather node below TupleGetItem
      if (tuple_get_item_node_users.size() != 1 ||
          !IsPrimitiveCNode(tuple_get_item_node_users.front().first, prim::kPrimAllGather)) {
        MS_LOG(INFO) << "The user of " << tuple_get_item_cnode->DebugString()
                     << " can only be a AllGather Node. Skip it.";
        return;
      }
      //      auto all_gather_node = tuple_get_item_node_users.front().first;
      //      auto &all_gather_node_users = manager->node_users()[all_gather_node];
      //      if (std::any_of(all_gather_node_users.begin(), all_gather_node_users.end(),
      //                      [](const std::pair<AnfNodePtr, int> &node_user_pair) {
      //                        // TODO: 补充判断micro属性
      //                        return !IsPrimitiveCNode(node_user_pair.first, prim::kPrimStridedSlice);
      //                      })) {
      //        MS_LOG(WARNING) << "The user of all_gather_cnode is not satisfied, skip it.";
      //        continue;
      //      }
      MS_LOG(WARNING) << "===llb_debug===begin to optimize the input's memory";
      OptimizePeakMemoryForInput(tuple_get_item_cnode);
    }
  }
  MS_LOG(WARNING) << "===llb_debug===Finish optimize the input's memory";
  return;
}
}  // namespace parallel
}  // namespace mindspore
