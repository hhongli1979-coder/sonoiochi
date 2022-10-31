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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_OP_CUT_INFO_UTILS_UTILS_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_OP_CUT_INFO_UTILS_UTILS_H_

#include <vector>
#include <optional>
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "graph/axis_type_info.h"

namespace mindspore {
namespace opt {
class OpCutInfoUtils {
 public:
  static std::vector<::ge::AxisTypeInfo> GetAxisTypeInfo(const CNodePtr &node);
  static bool GetNewOpSliceInfo(const FuncGraphPtr &graph);
  static std::optional<::ge::AxisTypeInfo> GetUsedAxisTypeInfo(const CNodePtr &node, const CutPlan &cut_plan);

 private:
  static bool SetSplitAxisInfoToCalcInfo(const ::ge::AxisTypeInfo &axis_type_info, const OpCalcInfoPtr &op_calc_info);
  static bool SetReduceAxisInfoToCalcInfo(const ::ge::AxisTypeInfo &axis_type_info, const OpCalcInfoPtr &op_calc_info);
  static bool ConvertAxisTypeInfoToCalcInfo(const std::vector<::ge::AxisTypeInfo> &axis_type_infos,
                                            const OpCalcInfoPtr &op_calc_info);
  static std::optional<::ge::AxisTypeInfo> MatchAxisTypeInfo(const std::vector<::ge::CutInfo> &input_cut_tensors,
                                                             const CutPlan &cut_plan,
                                                             const ::ge::AxisTypeInfo &axis_type_tmp);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_OP_CUT_INFO_UTILS_UTILS_H_
