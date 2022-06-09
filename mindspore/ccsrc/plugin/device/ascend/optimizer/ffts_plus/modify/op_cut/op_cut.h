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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_OP_CUT_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_OP_CUT_H_
#include <vector>
#include <memory>
#include <string>
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"

namespace mindspore {
namespace opt {
enum OverlapFlag : uint32_t {
  kNoOverlap = 0,
  kOverlap = 1,
  kNoOverlapInOverlapStruct = 2,
};

struct TensorCut {
  int32_t tensor_idx = -1;                // tensor index in input/output
  OverlapFlag overlap_flag = kNoOverlap;  // if is overlap (used by split input)
  std::vector<int64_t> axes;  // axis to be splitd (used by input/split output), currently only support one axis
  kernel::OpReduceType reduce_type =
    kernel::OpReduceType::REDUCE_ADD;  // reduce type for output (used by reduce output)
  bool is_atomic = false;              // if op is atomic (used by reduce output)
};

struct CutPlan {
  bool is_reduce = false;  // if is reduce
  int32_t cut_id = -1;
  std::vector<TensorCut> in_tensor_cuts;
  std::vector<TensorCut> out_tensor_cuts;
};

struct TensorReduceInfo {
  int32_t tensor_idx = -1;
  int64_t axis = -1;
  kernel::OpReduceType reduce_type = kernel::OpReduceType::REDUCE_ADD;
};

class NodeCalcInfo {
 public:
  explicit NodeCalcInfo(const CNodePtr &node);
  ~NodeCalcInfo() = default;

  bool GetInputTensorShapeDim(size_t tensor_idx, size_t axis, int64_t *dim_value) const;
  bool GetOutputTensorShapeDim(size_t tensor_idx, size_t axis, int64_t *dim_value) const;
  size_t GetMaxCutNumOfCutPlan(size_t cut_plan_idx) const;  // get max cut num of one cut plan
  size_t GetMaxCutNumOfNode() const;                        // get max cut num of the node
  size_t GetMaxCutNumOfNAxis() const;                       // get max cut num of N axis
  bool GetCutPlan(size_t cut_plan_idx, CutPlan *cut_plan) const;
  void AddCutPlan(const CutPlan &cut_plan);
  size_t GetCutPlanNum() const { return cut_plans_.size(); }

  bool IsHighestAxis(size_t cut_plan_idx) const;  // if the cut plan cut for highest axis

 private:
  bool IsValidInputTensorCut(const TensorCut &tensor_cut) const;
  bool IsValidOutputTensorCut(const TensorCut &tensor_cut) const;
  bool IsValidCutPlan(const CutPlan &cut_plan) const;
  bool IsHighestAxis(const CutPlan &cut_plan) const;

  std::vector<CutPlan> cut_plans_;  // cut plans which may be used later, parsed form OpCalcInfo
  std::string node_name_;
  std::vector<std::vector<int64_t>> in_tensor_shapes_;   // device shape of inputs of original node
  std::vector<std::vector<int64_t>> out_tensor_shapes_;  // device shape of outputs of original node
};

using NodeCalcInfoPtr = std::shared_ptr<NodeCalcInfo>;

// Parse & get cut plans from OpCalcInfo according to indexes in OpCuts
bool ParseOpCutInfo(const kernel::OpCalcInfo &op_calc_info, const std::vector<OpCut> &op_cuts,
                    const NodeCalcInfoPtr &node_calc_info);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_OP_CUT_H_
