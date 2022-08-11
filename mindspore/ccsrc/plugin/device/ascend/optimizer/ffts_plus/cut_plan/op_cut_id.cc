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

#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/op_cut_id.h"
#include <string>
#include <algorithm>
#include <utility>
#include "ir/graph_utils.h"
#include "utils/anf_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/ascend/optimizer/ffts_plus/checker/checker.h"
#include "backend/common/optimizer/helper.h"

namespace mindspore {
namespace opt {
namespace {
bool HasSameCutId(const std::vector<int64_t> &lhs, const std::vector<int64_t> &rhs) {
  for (auto i : lhs) {
    if (std::any_of(rhs.begin(), rhs.end(), [i](const int64_t j) { return i == j; })) {
      return true;
    }
  }
  return false;
}

std::string TransDefaultFormat(const std::string &orig_format, const std::vector<int64_t> &shape) {
  if (orig_format != kOpFormat_DEFAULT) {
    return orig_format;
  }
  std::string ret_format = shape.size() == kNCHWShapeSize ? kOpFormat_NCHW : kOpFormat_ND;
  return ret_format;
}
}  // namespace

void OpCutId::DefaultSplitCutSelection(const OpCalcInfo &op_calc_info,
                                       std::map<int64_t, std::map<int64_t, int64_t>> *input_common) {
  input_common->clear();
  const auto &split_map = op_calc_info.GetAxisSplitMaps();
  for (size_t i = 0; i < split_map.size(); ++i) {
    for (const auto &input_cut : split_map[i]->GetInputSplitInfos()) {
      MS_EXCEPTION_IF_NULL(input_cut);
      for (auto axis : input_cut->GetAxis()) {
        (*input_common)[input_cut->GetIndex()][axis] = SizeToLong(i);
      }
    }
  }
}

void OpCutId::MatchReduceInfo(const OpCalcInfo &op_calc_info,
                              const std::map<int64_t, std::map<int64_t, int64_t>> &input_common,
                              std::vector<OpCut> *op_cuts) {
  std::vector<bool> cut_used(op_calc_info.GetAxisSplitMaps().size(), false);
  std::vector<AxisReduceMapPtr> reduce_maps = op_calc_info.GetAxisReduceMaps();
  for (size_t i = 0; i < reduce_maps.size(); ++i) {
    OpCut cut;
    cut.reduce_cut_index = SizeToInt(i);
    for (const auto &input_cut : reduce_maps[i]->GetInputReduceInfos()) {
      MS_EXCEPTION_IF_NULL(input_cut);
      auto split_idx = input_common.find(input_cut->GetIndex());
      if (split_idx == input_common.end()) {
        continue;
      }
      for (auto axis : input_cut->GetAxis()) {
        auto split_axis = split_idx->second.find(axis);
        if (split_axis == split_idx->second.end()) {
          continue;
        }
        cut.split_cut_index = split_axis->second;
        cut_used[cut.split_cut_index] = true;
        break;
      }
    }
    (void)op_cuts->emplace_back(std::move(cut));
  }
  for (size_t i = 0; i < cut_used.size(); ++i) {
    if (!cut_used[i]) {
      OpCut cut;
      cut.split_cut_index = static_cast<int32_t>(i);
      (void)op_cuts->emplace_back(cut);
    }
  }
}

void OpCutId::EraseSplitUnSupportFormat(const AnfNodePtr &node, const std::vector<AxisSplitMapPtr> &split_maps,
                                        std::vector<OpCut> *op_cuts) {
  if (split_maps.empty()) {
    return;
  }
  for (auto iter = op_cuts->begin(); iter != op_cuts->end();) {
    if ((*iter).split_cut_index <= -1) {
      iter++;
      continue;
    }
    auto split_index = IntToSize((*iter).split_cut_index);
    if (split_index >= split_maps.size()) {
      MS_LOG(EXCEPTION) << "split index:" << split_index << " is invalid";
    }
    auto split_map = split_maps[split_index];
    MS_EXCEPTION_IF_NULL(split_map);

    // process input
    bool input_not_support = false;
    for (const auto &input_info : split_map->GetInputSplitInfos()) {
      MS_EXCEPTION_IF_NULL(input_info);
      auto index = input_info->GetIndex();
      const auto &ori_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, index);
      const auto &ori_format = kOpFormat_DEFAULT;
      const auto &dev_shape = AnfAlgo::GetInputDeviceShape(node, index);
      const auto &dev_format = AnfAlgo::GetInputFormat(node, index);
      const auto &ge_ori_format = TransDefaultFormat(ori_format, ori_shape);
      const auto &ge_dev_format = TransDefaultFormat(dev_format, dev_shape);
      MS_LOG(INFO) << "Current node" << node->DebugString() << "'s input ori_shape is " << ori_shape
                   << "and dev_shape is " << dev_shape;
      MS_LOG(INFO) << "Current node" << node->DebugString() << "'s input dev_format is " << dev_format;
      if ((ge_ori_format != ge_dev_format) &&
          (!CheckSupportFormat(dev_shape, ge_dev_format, ori_shape, ge_ori_format))) {
        iter = op_cuts->erase(iter);
        input_not_support = true;
        break;
      }
    }
    if (input_not_support) {
      continue;
    }

    // process output
    bool output_not_support = false;
    for (const auto &output_info : split_map->GetOutputSplitInfos()) {
      MS_EXCEPTION_IF_NULL(output_info);
      auto index = output_info->GetIndex();
      const auto &ori_shape = common::AnfAlgo::GetOutputInferShape(node, index);
      const auto &ori_format = kOpFormat_DEFAULT;
      const auto &dev_shape = AnfAlgo::GetOutputDeviceShape(node, index);
      const auto &dev_format = AnfAlgo::GetOutputFormat(node, index);
      const auto &ge_ori_format = TransDefaultFormat(ori_format, ori_shape);
      const auto &ge_dev_format = TransDefaultFormat(dev_format, dev_shape);
      MS_LOG(INFO) << "Current node" << node->DebugString() << "'s output ori_shape is " << ori_shape
                   << "and dev_shape is " << dev_shape;
      MS_LOG(INFO) << "Current node" << node->DebugString() << "'s output dev_format is " << dev_format;
      if ((ge_ori_format != ge_dev_format) &&
          (!CheckSupportFormat(dev_shape, ge_dev_format, ori_shape, ge_ori_format))) {
        iter = op_cuts->erase(iter);
        output_not_support = true;
        break;
      }
    }
    if (output_not_support) {
      continue;
    }
    iter++;
  }
}

void OpCutId::EraseReduceUnSupportFormat(const AnfNodePtr &node, const std::vector<AxisReduceMapPtr> &reduce_maps,
                                         std::vector<OpCut> *op_cuts) {
  if (reduce_maps.empty()) {
    return;
  }
  for (auto iter = op_cuts->begin(); iter != op_cuts->end();) {
    if ((*iter).reduce_cut_index <= -1) {
      iter++;
      continue;
    }
    auto reduce_index = IntToSize((*iter).reduce_cut_index);
    if (reduce_index >= reduce_maps.size()) {
      MS_LOG(EXCEPTION) << "reduce index:" << reduce_index << " is invalid";
    }
    auto reduce_map = reduce_maps[reduce_index];
    MS_EXCEPTION_IF_NULL(reduce_map);

    // process input
    bool not_reduce_support = false;
    for (const auto &input_info : reduce_map->GetInputReduceInfos()) {
      MS_EXCEPTION_IF_NULL(input_info);
      auto index = input_info->GetIndex();
      const auto &ori_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, index);
      const auto &ori_format = kOpFormat_DEFAULT;
      const auto &dev_shape = AnfAlgo::GetInputDeviceShape(node, index);
      const auto &dev_format = AnfAlgo::GetInputFormat(node, index);
      const auto &ge_ori_format = TransDefaultFormat(ori_format, ori_shape);
      const auto &ge_dev_format = TransDefaultFormat(dev_format, dev_shape);
      MS_LOG(INFO) << "Current node" << node->DebugString() << "'s input ori_shape is " << ori_shape
                   << "and dev_shape is " << dev_shape;
      MS_LOG(INFO) << "Current node" << node->DebugString() << "'s input dev_format is " << dev_format;
      if ((ge_ori_format != ge_dev_format) &&
          (!CheckSupportFormat(dev_shape, ge_dev_format, ori_shape, ge_ori_format))) {
        iter = op_cuts->erase(iter);
        not_reduce_support = true;
        break;
      }
    }
    if (not_reduce_support) {
      continue;
    }
    iter++;
  }
}

void OpCutId::EraseUnSupportFormat(const AnfNodePtr &node, const kernel::OpCalcInfo &op_calc_info,
                                   std::vector<OpCut> *op_cuts) {
  if (op_cuts->empty()) {
    return;
  }
  const auto &split_maps = op_calc_info.GetAxisSplitMaps();
  EraseSplitUnSupportFormat(node, split_maps, op_cuts);
  const auto &reduce_maps = op_calc_info.GetAxisReduceMaps();
  EraseReduceUnSupportFormat(node, reduce_maps, op_cuts);
}

void OpCutId::MergeSplitReduce() {
  const auto &node_list = TopoSort(graph_->get_return());
  for (auto &node : node_list) {
    if (!AnfUtils::IsRealCNodeKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    kernel::OpCalcInfo op_calc_info;
    if (!kernel::OpSliceUtil::GetOpSliceInfo(cnode, op_calc_info)) {
      continue;
    }
    // first: input index, second.first: split axis, second.second: index of split_map
    std::map<int64_t, std::map<int64_t, int64_t>> input_common;
    DefaultSplitCutSelection(op_calc_info, &input_common);
    std::vector<OpCut> op_cuts;
    MatchReduceInfo(op_calc_info, input_common, &op_cuts);
    MS_LOG(INFO) << "Current node [" << node->fullname_with_scope() << "] has total " << op_cuts.size()
                 << " segmentation schemes.";
    EraseUnSupportFormat(cnode, op_calc_info, &op_cuts);
    if (!op_cuts.empty()) {
      node_op_cut_[cnode] = op_cuts;
    }
    MS_LOG(INFO) << "After erase, node [" << node->fullname_with_scope() << "] has " << op_cuts.size()
                 << " segmentation schemes left.";
  }
}

void OpCutId::UpdateInputDegree(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto user_list = GetRealNodeUsedList(graph_, node);
  MS_EXCEPTION_IF_NULL(user_list);
  for (auto &output_info : *user_list) {
    auto output_node = output_info.first;
    if (!AnfUtils::IsRealCNodeKernel(output_node)) {
      continue;
    }
    auto cnode = output_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto iter = input_degree_.find(cnode);
    if (iter == input_degree_.end()) {
      continue;
    }
    input_degree_[cnode]--;
    if (input_degree_[cnode] < 0) {
      MS_LOG(EXCEPTION) << "Error input size with node:" << cnode->DebugString();
    }
    if (input_degree_[cnode] == 0) {
      exposed_nodes_.push(cnode);
    }
  }
}

void OpCutId::TopoInit() {
  const auto &node_list = TopoSort(graph_->get_return());
  // CNodes
  for (auto node : node_list) {
    if (!AnfUtils::IsRealCNodeKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    input_degree_[cnode] = SizeToLong(cnode->size()) - 1;
    if (input_degree_[cnode] < 0) {
      MS_LOG(EXCEPTION) << "Error input size with node:" << cnode->DebugString();
    }
    if (input_degree_[cnode] == 0) {
      exposed_nodes_.push(cnode);
    }
  }
  // Other nodes
  for (auto node : node_list) {
    if (IsValueNode<Primitive>(node) || AnfUtils::IsRealCNodeKernel(node)) {
      continue;
    }
    UpdateInputDegree(node);
  }
}

void OpCutId::GetNextTopoNodes(std::vector<CNodePtr> *order) {
  order->clear();
  size_t len = exposed_nodes_.size();
  for (size_t i = 0; i < len; ++i) {
    auto node = exposed_nodes_.front();
    MS_EXCEPTION_IF_NULL(node);
    exposed_nodes_.pop();
    order->push_back(node);
    UpdateInputDegree(node);
  }
}

void OpCutId::GetInputAxisSumAndOverlap(const AxisSplitMapPtr &split_map, int64_t *input_axis_sum, int64_t *overlap) {
  for (const auto &input_cut : split_map->GetInputSplitInfos()) {
    MS_EXCEPTION_IF_NULL(input_cut);
    *input_axis_sum += input_cut->GetAxis()[0];
    if (input_cut->GetHeadOverLap().size() == 0) {
      *overlap = 0;
    } else if (input_cut->GetHeadOverLap()[0] != -1) {
      *overlap = 1;
    }
  }
}

void OpCutId::GetOutputAxisSum(const AxisSplitMapPtr &split_map, const OpCut &op_cut, const CNodePtr &node, bool *pass,
                               int64_t *output_axis_sum) {
  const auto &user_map = GetRealNodeUsedListWithOutputIdx(graph_, node);
  MS_EXCEPTION_IF_NULL(user_map);
  for (const auto &output_tensor_cut : split_map->GetOutputSplitInfos()) {
    MS_EXCEPTION_IF_NULL(output_tensor_cut);
    auto index = output_tensor_cut->GetIndex();
    if (user_map->count(index) == 0) {
      MS_LOG(INFO) << "Can't find valid output index.";
      continue;
    }
    auto iter = user_map->equal_range(index);
    for (auto it = iter.first; it != iter.second; ++it) {
      const auto &output_info = it->second;
      bool output_pass = false;
      const auto &output_axis = output_tensor_cut->GetAxis();
      int64_t cut_id = op_cut.cut_id == -1 ? cut_count_ : op_cut.cut_id;
      if (!AnfUtils::IsRealCNodeKernel(output_info.first)) {
        MS_LOG(INFO) << "output node:" << output_info.first->DebugString() << " is not CNodePtr";
        continue;
      }
      auto output_cnode = output_info.first->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(output_cnode);
      output_pass = (GetNextOutputCutId(output_cnode, output_info.second - 1, output_axis, cut_id) || output_pass);
      if (output_pass) {
        *pass = true;
        *output_axis_sum = std::max(*output_axis_sum, output_axis[0]);
      }
    }
  }
}

bool OpCutId::GetNextOutputCutId(const CNodePtr &node, const int input_idx, const std::vector<int64_t> &output_axis,
                                 const int64_t cut_id) {
  MS_EXCEPTION_IF_NULL(node);
  if (input_degree_.count(node) == 0 || input_degree_[node] != 0) {
    MS_LOG(INFO) << "node's input_degree is invalid.";
    return false;
  }
  if (node_op_cut_.count(node) == 0) {
    MS_LOG(INFO) << "node's op_cut is invalid.";
    return false;
  }
  if (output_axis.empty()) {
    MS_LOG(INFO) << "output_axis is empty.";
    return false;
  }
  OpCalcInfo op_calc_info;
  if (!kernel::OpSliceUtil::GetOpSliceInfo(node, op_calc_info)) {
    return false;
  }
  return MatchNodeAxis(node, input_idx, output_axis, cut_id, op_calc_info);
}

bool OpCutId::MatchNodeAxis(const CNodePtr &node, const int input_idx, const std::vector<int64_t> &output_axis,
                            const int64_t cut_id, const OpCalcInfo &op_calc_info) {
  MS_EXCEPTION_IF_NULL(node);
  auto &op_cut_list = node_op_cut_[node];
  for (size_t i = 0; i < op_cut_list.size(); ++i) {
    int64_t split_index = op_cut_list[i].split_cut_index;
    if (split_index != -1) {
      auto split_maps = op_calc_info.GetAxisSplitMaps();
      auto index = LongToSize(split_index);
      if (index >= split_maps.size() || split_maps[index] == nullptr) {
        return false;
      }
      for (const auto &tensor_cut : split_maps[index]->GetInputSplitInfos()) {
        MS_EXCEPTION_IF_NULL(tensor_cut);
        if (tensor_cut->GetIndex() == IntToSize(input_idx) && NodeAxisMatchSplit(output_axis, tensor_cut)) {
          node_op_cut_[node][i].cut_id = cut_id;
          cut_nodes_[cut_id].push_back(node);
          return true;
        }
      }
    }

    int64_t reduce_index = op_cut_list[i].reduce_cut_index;
    if (reduce_index != -1) {
      auto reduce_maps = op_calc_info.GetAxisReduceMaps();
      auto index = LongToSize(reduce_index);
      if (index >= reduce_maps.size() || reduce_maps[index] == nullptr) {
        return false;
      }
      for (const auto &tensor_cut : reduce_maps[index]->GetInputReduceInfos()) {
        MS_EXCEPTION_IF_NULL(tensor_cut);
        if (tensor_cut->GetIndex() == IntToSize(input_idx) && NodeAxisMatchReduce(output_axis, tensor_cut)) {
          node_op_cut_[node][i].cut_id = cut_id;
          cut_nodes_[cut_id].push_back(node);
          return true;
        }
      }
    }
  }
  return false;
}

bool OpCutId::NodeAxisMatchSplit(const std::vector<int64_t> &output_axis, const InputSplitInfoPtr &next_input) const {
  if (next_input == nullptr || output_axis.empty()) {
    return false;
  }
  const auto &cut_axis = next_input->GetAxis();
  if (cut_axis.empty()) {
    return false;
  }
  // TODO(lqk) IsEnableL2Cache && !oneBatchGraphFlag_
  return (cut_axis[0] == output_axis[0]);
}

bool OpCutId::NodeAxisMatchReduce(const std::vector<int64_t> &output_axis, const InputReduceInfoPtr &next_input) const {
  if (next_input == nullptr || output_axis.empty()) {
    return false;
  }
  const auto &cut_axis = next_input->GetAxis();
  if (cut_axis.empty()) {
    return false;
  }
  // TODO(lqk) IsEnableL2Cache && !oneBatchGraphFlag_
  return (cut_axis[0] == output_axis[0]);
}

void OpCutId::SetOpCutInfo(const CNodePtr &node, const int64_t input_axis_sum, const int64_t output_axis_sum,
                           const int64_t overlap, OpCut *op_cut) {
  if (op_cut->cut_id == -1) {
    op_cut->cut_id = cut_count_;
    cut_count_++;
    cut_complex_[op_cut->cut_id].cut_length = 1;
    cut_complex_[op_cut->cut_id].output_axis_sum = input_axis_sum;
  }
  cut_complex_[op_cut->cut_id].cut_length++;
  cut_complex_[op_cut->cut_id].output_axis_sum += output_axis_sum;
  cut_complex_[op_cut->cut_id].overlap_op_count += overlap;

  cut_nodes_[op_cut->cut_id].push_back(node);
}

bool OpCutId::MatchNextNodeCutId(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (node_op_cut_.find(node) == node_op_cut_.end()) {
    return false;
  }
  OpCalcInfo op_calc_info;
  if (!kernel::OpSliceUtil::GetOpSliceInfo(node, op_calc_info)) {
    return false;
  }
  for (auto &op_cut : node_op_cut_[node]) {
    if (op_cut.split_cut_index < 0 || IntToSize(op_cut.split_cut_index) >= op_calc_info.GetAxisSplitMaps().size()) {
      return false;
    }
    auto split_map = op_calc_info.GetAxisSplitMaps()[op_cut.split_cut_index];
    MS_EXCEPTION_IF_NULL(split_map);
    int64_t input_axis_sum = 0;
    int64_t overlap = 0;
    GetInputAxisSumAndOverlap(split_map, &input_axis_sum, &overlap);
    // TODO(lqk)
    // CheckMultiBatchHCut
    bool pass = false;
    int64_t output_axis_sum = 0;
    GetOutputAxisSum(split_map, op_cut, node, &pass, &output_axis_sum);
    if (pass) {
      SetOpCutInfo(node, input_axis_sum, output_axis_sum, overlap, &op_cut);
    }
  }
  return true;
}

void OpCutId::SelectGraphCutID() {
  std::map<CNodePtr, std::vector<int64_t>> node_cut_ids;
  for (auto &node_cut : node_op_cut_) {
    std::vector<int64_t> select_cut_ids;
    if (!node_cut.second.empty()) {
      // TODO(lqk): More select function
      std::transform(node_cut.second.begin(), node_cut.second.end(), std::back_inserter(select_cut_ids),
                     [](const OpCut op_cut) { return op_cut.cut_id; });
      node_cut_ids[node_cut.first] = select_cut_ids;
    }
  }

  RemoveUndeliverableCut(&node_cut_ids);

  for (auto node_cut : node_cut_ids) {
    std::vector<OpCut> op_cuts;
    for (auto cut_id : node_cut.second) {
      auto iter = std::find_if(node_op_cut_[node_cut.first].begin(), node_op_cut_[node_cut.first].end(),
                               [cut_id](const OpCut op_cut) { return op_cut.cut_id == cut_id; });
      if (iter != node_op_cut_[node_cut.first].end()) {
        op_cuts.push_back(*iter);
      }
    }
    node_op_cut_[node_cut.first] = std::move(op_cuts);
  }
}

void OpCutId::RemoveUndeliverableCut(std::map<CNodePtr, std::vector<int64_t>> *node_cut_ids) {
  for (auto &node_cut : node_op_cut_) {
    auto node = node_cut.first;
    if (node_cut_ids->find(node) == node_cut_ids->end()) {
      continue;
    }
    bool consecutive_cut = false;
    for (auto &pre_node : node->inputs()) {
      if (!AnfUtils::IsRealCNodeKernel(pre_node)) {
        continue;
      }
      auto pre_cnode = pre_node->cast<CNodePtr>();
      bool cut_flag = (node_cut_ids->find(pre_cnode) != node_cut_ids->end() &&
                       HasSameCutId((*node_cut_ids)[pre_cnode], (*node_cut_ids)[node]));
      if (cut_flag) {
        consecutive_cut = true;
        break;
      }
    }
    const auto &user_list = GetRealNodeUsedList(graph_, node);
    for (auto &next_node : *user_list) {
      if (!AnfUtils::IsRealCNodeKernel(next_node.first)) {
        continue;
      }
      auto cnode = next_node.first->cast<CNodePtr>();
      bool cut_flag = (node_cut_ids->find(cnode) != node_cut_ids->end() &&
                       HasSameCutId((*node_cut_ids)[cnode], (*node_cut_ids)[node]));
      if (cut_flag) {
        consecutive_cut = true;
        break;
      }
    }
    if (!consecutive_cut) {
      node_cut_ids->erase(node);
    }
  }
}

void OpCutId::SetOpCutId() {
  MergeSplitReduce();
  TopoInit();
  std::vector<CNodePtr> order;
  GetNextTopoNodes(&order);
  while (!order.empty()) {
    for (const auto &node : order) {
      bool ret = MatchNextNodeCutId(node);
      if (!ret) {
        MS_LOG(INFO) << "Node:" << node->DebugString() << " can't match any cut id!";
      }
    }
    GetNextTopoNodes(&order);
  }
  if (cut_nodes_.empty()) {
    MS_LOG(INFO) << "Find cut index failed!";
    return;
  }
  SelectGraphCutID();
}
}  // namespace opt
}  // namespace mindspore
