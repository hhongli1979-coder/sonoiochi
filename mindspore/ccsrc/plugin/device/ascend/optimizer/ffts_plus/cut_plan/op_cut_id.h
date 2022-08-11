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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_CUT_PLAN_OP_CUT_INDEX_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_CUT_PLAN_OP_CUT_INDEX_H_
#include <map>
#include <vector>
#include <queue>
#include "ir/anf.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"

namespace mindspore {
namespace opt {
using OpCalcInfo = kernel::OpCalcInfo;
using AxisReduceMapPtr = kernel::AxisReduceMapPtr;
using AxisSplitMapPtr = kernel::AxisSplitMapPtr;
using InputSplitInfoPtr = kernel::InputSplitInfoPtr;
using InputReduceInfoPtr = kernel::InputReduceInfoPtr;

class OpCutId {
 public:
  explicit OpCutId(const KernelGraphPtr &graph) : graph_(graph) {}
  ~OpCutId() = default;

  void SetOpCutId();
  const std::map<CNodePtr, std::vector<OpCut>> &NodeCutId() const { return node_op_cut_; }

 private:
  void UpdateInputDegree(const AnfNodePtr &node);
  void TopoInit();
  void GetNextTopoNodes(std::vector<CNodePtr> *order);

  void GetInputAxisSumAndOverlap(const AxisSplitMapPtr &split_map, int64_t *input_axis_sum, int64_t *overlap);
  void GetOutputAxisSum(const AxisSplitMapPtr &split_map, const OpCut &op_cut, const CNodePtr &node, bool *pass,
                        int64_t *output_axis_sum);
  bool GetNextOutputCutId(const CNodePtr &node, const int input_idx, const std::vector<int64_t> &output_axis,
                          const int64_t cut_id);
  bool MatchNodeAxis(const CNodePtr &node, const int input_idx, const std::vector<int64_t> &output_axis,
                     const int64_t cut_id, const OpCalcInfo &op_calc_info);
  void SetOpCutInfo(const CNodePtr &node, const int64_t input_axis_sum, const int64_t output_axis_sum,
                    const int64_t overlap, OpCut *op_cut);
  bool MatchNextNodeCutId(const CNodePtr &node);
  bool NodeAxisMatchSplit(const std::vector<int64_t> &output_axis, const InputSplitInfoPtr &next_input) const;
  bool NodeAxisMatchReduce(const std::vector<int64_t> &output_axis, const InputReduceInfoPtr &next_input) const;

  void MergeSplitReduce();
  void DefaultSplitCutSelection(const OpCalcInfo &op_calc_info,
                                std::map<int64_t, std::map<int64_t, int64_t>> *input_common);
  void MatchReduceInfo(const OpCalcInfo &op_calc_info, const std::map<int64_t, std::map<int64_t, int64_t>> &common,
                       std::vector<OpCut> *op_cuts);

  void EraseSplitUnSupportFormat(const AnfNodePtr &node, const std::vector<AxisSplitMapPtr> &split_maps,
                                 std::vector<OpCut> *op_cuts);
  void EraseReduceUnSupportFormat(const AnfNodePtr &node, const std::vector<AxisReduceMapPtr> &reduce_maps,
                                  std::vector<OpCut> *op_cuts);
  void EraseUnSupportFormat(const AnfNodePtr &node, const kernel::OpCalcInfo &op_calc_info,
                            std::vector<OpCut> *op_cuts);

  void SelectGraphCutID();
  void RemoveUndeliverableCut(std::map<CNodePtr, std::vector<int64_t>> *node_cut_ids);

  KernelGraphPtr graph_;
  std::map<CNodePtr, std::vector<OpCut>> node_op_cut_{};
  std::map<CNodePtr, int64_t> input_degree_{};
  std::queue<CNodePtr> exposed_nodes_{};

  int64_t cut_count_{0};
  std::map<int64_t, CutComplex> cut_complex_{};
  std::map<int64_t, std::vector<CNodePtr>> cut_nodes_{};
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_CUT_PLAN_OP_CUT_INDEX_H_
