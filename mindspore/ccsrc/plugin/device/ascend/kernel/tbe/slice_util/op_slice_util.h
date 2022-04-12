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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_OP_SLICE_UTIL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_OP_SLICE_UTIL_H_

#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_info.h"
#include "ir/anf.h"
#include "mindapi/base/shape_vector.h"

namespace mindspore::kernel {
using FillupSliceInfo = std::function<void(const CNodePtr &, OpCalcInfo &, const bool &)>;
using FillupSliceInfoPtr = std::shared_ptr<FillupSliceInfo>;

enum SlicePattern {
  ELEMENT_WISE = 0,
  ELEMENT_WISE_BROADCAST,
  BROADCAST,
  SLIDING_WINDOW,
  SLIDING_WINDOW_DECONV,
  CUBE_MATMUL,
  SLICE_PATTERN_REDUCE,
  SLICE_PATTERN_RESIZE,
  SLICE_PATTERN_SCATTER,
  SLICE_PATTERN_SEGMENT,
  PATTERN_RESERVED
};

class OpSliceUtil {
 public:
  // set op slice info for node according to slice pattern
  static bool SetOpSliceInfo(const CNodePtr &node, const SlicePattern &slice_pattern, const bool &support_stride_write);

 private:
  static FillupSliceInfoPtr QuerySliceInfoFiller(const SlicePattern &slice_pattern);
  static bool IsSupportL1Fusion(const CNodePtr &node);

  static void FillupElemwiseSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupElemwiseBroadcastSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupBroadcastSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupSlidingWindowSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupSlidingWindowDeconvSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupCubeMatmulSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupReduceSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupResizeSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupScatterSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static void FillupSegmentSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw);
  static bool SetElemWiseSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                   const bool &has_scalar, const bool &sup_sw, const bool &is_filter_dynamic = false);
  // for the condition that node inputs need to broadcast
  static bool SetElemWiseBroadcastSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps);
  static bool SetSlidingWindowSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                        const bool &sup_sw);
  static bool SetSlidingWindowDeconvSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                              const bool &sup_sw);
  static bool SetCubeMatmulSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                     const bool &sup_sw);
  static bool SetCubeMatmulReduceInfo(const CNodePtr &node, std::vector<AxisReduceMapPtr> &axis_reduce_maps,
                                      const bool &sup_sw);
  static bool SetReduceSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                 const bool &sup_sw);
  static bool CheckElemwiseInputAndOutput(const CNodePtr &node, const bool &has_scalar);
  static bool CheckElemwiseBroadcastInputAndOutput(const CNodePtr &node);
  static bool CheckReduceInputAndOutput(const CNodePtr &node);
  // add split info to split map for every inputs and return amount
  static size_t SetInputSplitInfo(const CNodePtr &node, const AxisSplitMapPtr &axis_split_map, const size_t &axis,
                                  const bool &has_scalar, const bool &sup_sw);
  // add split info to split map for every outputs and return amount
  static size_t SetOutputSplitInfo(const CNodePtr &node, const AxisSplitMapPtr &axis_split_map, const size_t &axis,
                                   const bool &has_scalar, const bool &sup_sw);
  static void EmplaceInputSplitInfo(const AxisSplitMapPtr &axis_split_map, size_t input_idx, const size_t &input_axis,
                                    const bool &sup_sw);
  static void EmplaceOutputSplitInfo(const AxisSplitMapPtr &axis_split_map, size_t output_idx,
                                     const size_t &output_axis, const bool &sup_sw);
  static void EmplaceInputReduceInfo(const AxisReduceMapPtr &axis_reduce_map, size_t input_idx,
                                     const size_t &input_axis, const bool &sup_sw);
  static void EmplaceOutputReduceInfo(const AxisReduceMapPtr &axis_reduce_map, size_t output_idx,
                                      const OpReduceType &reduce_type, const bool &is_atomic);
  static InputSplitInfo GetInputSplitInfo(size_t input_idx, const size_t &input_axis, const bool &sup_sw);
  static OutputSplitInfo GetOutputSplitInfo(size_t output_idx, const size_t &output_axis, const bool &sup_sw);
  static InputReduceInfo GetInputReduceInfo(size_t input_idx, const size_t &input_axis, const bool &sup_sw);
  static OutputReduceInfo GetOutputReduceInfo(size_t output_idx, const OpReduceType &reduce_type,
                                              const bool &is_atomic);
  static bool IsInputDynamicDim(const CNodePtr &node, size_t input_idx);
  static std::string GetOutputFormat(const CNodePtr &node, size_t output_idx);
  static std::string GetInputFormat(const CNodePtr &node, size_t input_idx);
  static ShapeVector GetOutputDeviceShapeForTbeBuild(const AnfNodePtr &node, size_t output_idx);
  static ShapeVector GetInputDeviceShapeForTbeBuild(const AnfNodePtr &node, size_t input_idx);
  static std::set<size_t> ClacPositiveReducedAxes(const std::vector<int64_t> &axes, size_t dim_size,
                                                  const std::string &format);
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_OP_SLICE_UTIL_H_
