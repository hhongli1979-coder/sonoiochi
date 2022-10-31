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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_COMMON_CUT_UTILS_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_COMMON_CUT_UTILS_H_
#include <vector>
#include <memory>
#include <string>
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"

namespace mindspore {
namespace opt {
using OpCalcInfo = kernel::OpCalcInfo;
using OpCalcInfoPtr = kernel::OpCalcInfoPtr;
using AxisSplitMap = kernel::AxisSplitMap;
using AxisSplitMapPtr = kernel::AxisSplitMapPtr;
using AxisReduceMap = kernel::AxisReduceMap;
using AxisReduceMapPtr = kernel::AxisReduceMapPtr;
using InputSplitInfo = kernel::InputSplitInfo;
using InputSplitInfoPtr = kernel::InputSplitInfoPtr;
using InputReduceInfo = kernel::InputReduceInfo;
using InputReduceInfoPtr = kernel::InputReduceInfoPtr;
using OutputSplitInfo = kernel::OutputSplitInfo;
using OutputSplitInfoPtr = kernel::OutputSplitInfoPtr;
using OutputReduceInfo = kernel::OutputReduceInfo;
using OutputReduceInfoPtr = kernel::OutputReduceInfoPtr;
using OpReduceType = kernel::OpReduceType;
using OpL1FusionType = kernel::OpL1FusionType;

struct OpCut {
  int32_t split_cut_index = -1;
  int32_t reduce_cut_index = -1;
  int32_t cut_id = -1;
};

enum OverlapFlag : uint32_t {
  kNoOverlap = 0,
  kOverlap = 1,
  kNoOverlapInOverlapStruct = 2,
};

struct CutComplex {
  int64_t cut_length = 0;
  int64_t output_axis_sum = 0;
  int64_t overlap_op_count = 0;
  bool operator<(const CutComplex &rhs) const {
    if (cut_length < rhs.cut_length) {
      return true;
    }
    if (cut_length == rhs.cut_length && output_axis_sum > rhs.output_axis_sum) {
      return true;
    }
    if (cut_length == rhs.cut_length && output_axis_sum == rhs.output_axis_sum &&
        overlap_op_count > rhs.overlap_op_count) {
      return true;
    }
    return false;
  }
};

struct TensorCut {
  int32_t tensor_idx = -1;                // tensor index in input/output
  OverlapFlag overlap_flag = kNoOverlap;  // if is overlap (used by split input)
  std::vector<int64_t> axes;              // axis to be splitd (used by input/split output)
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
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_COMMON_CUT_UTILS_H_
