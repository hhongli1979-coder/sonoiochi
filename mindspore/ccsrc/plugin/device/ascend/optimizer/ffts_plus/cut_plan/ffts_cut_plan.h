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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_CUT_PLAN_FFTS_CUT_PLAN_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_CUT_PLAN_FFTS_CUT_PLAN_H_
#include <vector>
#include <memory>
#include <string>
#include <map>
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"

namespace mindspore {
namespace opt {
class NodeCutPlanInfo {
 public:
  explicit NodeCutPlanInfo(const CNodePtr &node);
  ~NodeCutPlanInfo() = default;

  bool GetInputTensorShapeDim(size_t tensor_idx, size_t axis, int64_t *dim_value) const;
  bool GetOutputTensorShapeDim(size_t tensor_idx, size_t axis, int64_t *dim_value) const;
  size_t GetMaxCutNumOfCutPlan(size_t cut_plan_idx) const;  // get max cut num of one cut plan
  size_t GetMaxCutNumOfNode() const;                        // get max cut num of the node
  size_t GetMaxCutNumOfNAxis() const;                       // get max cut num of N axis
  bool GetCutPlan(size_t cut_plan_idx, CutPlan *cut_plan) const;
  void AddCutPlan(const CutPlan &cut_plan);

  const std::string node_name() const { return node_name_; }
  size_t GetCutPlanNum() const { return cut_plans_.size(); }

  size_t GetCutNum(size_t cut_plan_idx) const;
  int32_t GetCutId(size_t cut_plan_idx) const;

  bool IsHighestAxis(size_t cut_plan_idx) const;  // if the cut plan cut for highest axis

  std::vector<int32_t> GetAllInputTensorIdx() const;
  std::vector<int32_t> GetAllOutputTensorIdx() const;

  void UpdateCutPlansAndCuts(const std::vector<CutPlan> &cut_plans, const std::vector<size_t> &cuts);

  // TODO(tbd)
  // get {tensor idx : axes} with cut plan idx
  std::map<int64_t, std::vector<int64_t>> GetOutputTensorIdxAndAxis(size_t cut_plan_idx) const;
  std::vector<int32_t> GetInTensorIdx(size_t cut_plan_idx) const;
  std::vector<int32_t> GetOutTensorIdx(size_t cut_plan_idx) const;
  std::vector<int64_t> GetInTensorAxis(size_t cut_plan_idx, int32_t tensor_idx) const;
  std::vector<int64_t> GetOutTensorAxis(size_t cut_plan_idx, int32_t tensor_idx) const;

 private:
  bool IsValidInputTensorCut(const TensorCut &tensor_cut) const;
  bool IsValidOutputTensorCut(const TensorCut &tensor_cut) const;
  bool IsValidCutPlan(const CutPlan &cut_plan) const;
  bool IsHighestAxis(const CutPlan &cut_plan) const;

  std::vector<CutPlan> cut_plans_;
  std::vector<size_t> cuts_;
  std::string node_name_;
  std::vector<std::vector<int64_t>> in_tensor_shapes_;   // device shape of inputs of original node
  std::vector<std::vector<int64_t>> out_tensor_shapes_;  // device shape of outputs of original node
};

using NodeCutPlanInfoPtr = std::shared_ptr<NodeCutPlanInfo>;
using FFTSCutPlanInfo = std::map<std::string, NodeCutPlanInfoPtr>;

// Parse & get cut plans from OpCalcInfo according to indexes in OpCuts
bool ParseOpCutInfo(const AnfNodePtr &node, const kernel::OpCalcInfo &op_calc_info, const std::vector<OpCut> &op_cuts,
                    const NodeCutPlanInfoPtr &node_cut_plan_info);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_CUT_PLAN_FFTS_CUT_PLAN_H_
