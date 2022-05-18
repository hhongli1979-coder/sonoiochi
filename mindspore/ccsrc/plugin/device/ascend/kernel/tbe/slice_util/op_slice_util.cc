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

#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"

#include <map>
#include <memory>
#include <set>
#include <vector>
#include <string>
#include <numeric>
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_json.h"
#include "plugin/device/cpu/kernel/nnacl/op_base.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "kernel/common_utils.h"
#include "kernel/oplib/oplib.h"

namespace mindspore::kernel {
namespace {
constexpr size_t kFiveDimOmitSplitSize = 1;
constexpr size_t kFragzOmitSplitSize = 2;
constexpr size_t kAxisHIndex = 2;
constexpr size_t kAxisWIndex = 3;
constexpr size_t kReducedAxis = 4;
}  // namespace

bool OpSliceUtil::SetOpSliceInfo(const CNodePtr &node, const bool &support_stride_write) {
  MS_EXCEPTION_IF_NULL(node);
  auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set the slice info of node: " << node_name;
  // 1. not support output num == 0
  auto output_size = AnfUtils::GetOutputTensorNum(node);
  if (output_size == 0) {
    MS_LOG(DEBUG) << "Output of node: " << node_name << " is empty, no need to generate slice info";
    return true;
  }
  // 2. not support dynaminc shape
  if (AnfUtils::IsDimUnknown(node)) {
    MS_LOG(DEBUG) << "The dim num of output of node: " << node_name << " is unknown, no need to generate slice info";
    return true;
  }
  // 3. not support invalid slice pattern
  auto op_info = OpLib::FindOp(common::AnfAlgo::GetCNodeName(node), kernel::OpImplyType::kTBE);
  MS_EXCEPTION_IF_NULL(op_info);
  auto slice_info_filler = QuerySliceInfoFiller(op_info->slice_pattern());
  if (slice_info_filler == nullptr) {
    MS_LOG(WARNING) << "Node: " << node_name << " with slice pattern: " << op_info->slice_pattern()
                    << "is not currently supported";
    return false;
  }

  OpCalcInfo op_calc_info;
  MS_CHECK_TRUE_MSG(op_calc_info.Initialize(), false, "op_calc_info initialize failed");
  // fill up slice info for supported slice pattern
  (*slice_info_filler)(node, op_calc_info, support_stride_write);
  // set whether support l1fusion
  if (IsSupportL1Fusion(node)) {
    MS_LOG(DEBUG) << "Node: " << node_name << " support l1 fusion";
    op_calc_info.SetL1FusionEnable(OpL1FusionType::L1FUSION_BASIC);
  }

  auto op_calc_info_json = OpCalcInfoToJSON(op_calc_info);
  common::AnfAlgo::SetNodeAttr(kAttrOpSliceInfo, MakeValue(op_calc_info_json), node);
  MS_LOG(DEBUG) << "Set op slice info of node: " << node_name << " to: " << op_calc_info_json;
  return true;
}

bool OpSliceUtil::GetOpSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info) {
  if (!common::AnfAlgo::HasNodeAttr(kAttrOpSliceInfo, node)) {
    MS_LOG(INFO) << "Can not get op_calc_info attr from node: " << node->fullname_with_scope();
    return false;
  }
  auto op_calc_info_str = common::AnfAlgo::GetNodeAttr<std::string>(node, kAttrOpSliceInfo);
  return OpCalcInfoFromJSON(op_calc_info_str, op_calc_info);
}

FillupSliceInfoPtr OpSliceUtil::QuerySliceInfoFiller(const SlicePattern &slice_pattern) {
  static const std::map<SlicePattern, FillupSliceInfoPtr> split_func_map = {
    {ELEMENT_WISE, std::make_shared<FillupSliceInfo>(FillupElemwiseSliceInfo)},
    {ELEMENT_WISE_BROADCAST, std::make_shared<FillupSliceInfo>(FillupElemwiseBroadcastSliceInfo)},
    {BROADCAST, std::make_shared<FillupSliceInfo>(FillupBroadcastSliceInfo)},
    {SLIDING_WINDOW, std::make_shared<FillupSliceInfo>(FillupSlidingWindowSliceInfo)},
    {SLIDING_WINDOW_DECONV, std::make_shared<FillupSliceInfo>(FillupSlidingWindowDeconvSliceInfo)},
    {CUBE_MATMUL, std::make_shared<FillupSliceInfo>(FillupCubeMatmulSliceInfo)},
    {SLICE_PATTERN_REDUCE, std::make_shared<FillupSliceInfo>(FillupReduceSliceInfo)},
    {SLICE_PATTERN_RESIZE, std::make_shared<FillupSliceInfo>(FillupResizeSliceInfo)},
    {SLICE_PATTERN_SCATTER, std::make_shared<FillupSliceInfo>(FillupScatterSliceInfo)},
    {SLICE_PATTERN_SEGMENT, std::make_shared<FillupSliceInfo>(FillupSegmentSliceInfo)},
  };
  auto iter = split_func_map.find(slice_pattern);
  return iter == split_func_map.end() ? nullptr : iter->second;
}

bool OpSliceUtil::IsSupportL1Fusion(const CNodePtr &node) {
  static const std::set<std::string> l1_fusion_supported_ops = {
    "Conv2D",    "DepthwiseConv2D", "Deconvolution", "Pooling",     "FullyConnection", "AscendQuant",
    "ConcatV2D", "Eltwise",         "Scale",         "BNInference", "BNInferenceD"};
  MS_EXCEPTION_IF_NULL(node);
  return l1_fusion_supported_ops.find(node->type_name()) != l1_fusion_supported_ops.end();
}

void OpSliceUtil::FillupElemwiseSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as ELEMENT_WISE slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  auto ret = SetElemWiseSliceInfo(node, axis_split_maps, false, sup_sw);
  if (!ret) {
    MS_LOG(DEBUG) << "Node: " << node_name << " does not match ELEMENT_WISE pattern, do not set slice info";
    return;
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as ELEMENT_WISE slice pattern success";
}

void OpSliceUtil::FillupElemwiseBroadcastSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as ELEMENT_WISE_BROADCAST slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  if (!SetElemWiseSliceInfo(node, axis_split_maps, true, sup_sw, true)) {
    MS_LOG(DEBUG) << "Node: " << node_name
                  << " does not match ELEMENT_WISE pattern, try ELEMENT_WISE_BROADCAST pattern";
    if (!SetElemWiseBroadcastSliceInfo(node, axis_split_maps)) {
      MS_LOG(DEBUG) << "Node: " << node_name << " does not match ELEMENT_WISE_BROADCAST pattern, do not set slice info";
      return;
    }
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as ELEMENT_WISE_BROADCAST slice pattern success";
}

void OpSliceUtil::FillupBroadcastSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as BROADCAST slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  auto ret = SetElemWiseSliceInfo(node, axis_split_maps, false, sup_sw, true);
  if (!ret) {
    MS_LOG(DEBUG) << "Node: " << node_name << " does not match BROADCAST pattern, do not set slice info";
    return;
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as BROADCAST slice pattern success";
}

void OpSliceUtil::FillupSlidingWindowSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as SLIDING_WINDOW slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  auto ret = SetSlidingWindowSliceInfo(node, axis_split_maps, sup_sw);
  if (!ret) {
    MS_LOG(DEBUG) << "Node: " << node_name << " does not match SLIDING_WINDOW pattern, do not set slice info";
    return;
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as SLIDING_WINDOW slice pattern success";
}

void OpSliceUtil::FillupSlidingWindowDeconvSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info,
                                                     const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as SLIDING_WINDOW_DECONV slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  auto ret = SetSlidingWindowDeconvSliceInfo(node, axis_split_maps, sup_sw);
  if (!ret) {
    MS_LOG(DEBUG) << "Node: " << node_name << " does not match SLIDING_WINDOW_DECONV pattern, do not set slice info";
    return;
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as SLIDING_WINDOW_DECONV slice pattern success";
}

void OpSliceUtil::FillupCubeMatmulSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as CUBE_MATMUL slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  // split M and N axis
  auto ret = SetCubeMatmulSliceInfo(node, axis_split_maps, sup_sw);
  if (!ret) {
    MS_LOG(DEBUG) << "Node: " << node_name << " does not match CUBE_MATMUL pattern, do not set slice info";
    return;
  }
  // split K axis
  if (AnfUtils::GetInputTensorNum(node) > 2) {
    MS_LOG(DEBUG) << "Node: " << node_name << " has bias, can not split K axis";
  } else {
    std::vector<AxisReduceMapPtr> axis_reduce_maps;
    (void)SetCubeMatmulReduceInfo(node, axis_reduce_maps, sup_sw);
    op_calc_info.SetAxisReduceMaps(axis_reduce_maps);
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as CUBE_MATMUL slice pattern success";
}

void OpSliceUtil::FillupReduceSliceInfo(const CNodePtr &node, OpCalcInfo &op_calc_info, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  MS_LOG(DEBUG) << "Start to set node: " << node_name << " as REDUCE slice pattern";
  std::vector<AxisSplitMapPtr> axis_split_maps;
  auto ret = SetReduceSliceInfo(node, axis_split_maps, sup_sw);
  if (!ret) {
    MS_LOG(DEBUG) << "Node: " << node_name << " does not match REDUCE pattern, do not set slice info";
    return;
  }
  op_calc_info.SetAxisSplitMaps(axis_split_maps);
  MS_LOG(DEBUG) << "Set node: " << node_name << " as REDUCE slice pattern success";
}

void OpSliceUtil::FillupResizeSliceInfo(const CNodePtr & /* node */, OpCalcInfo & /* op_calc_info */,
                                        const bool & /* sup_sw */) {
  MS_LOG(INFO) << "Not support this pattern yet";
}

void OpSliceUtil::FillupScatterSliceInfo(const CNodePtr & /* node */, OpCalcInfo & /* op_calc_info */,
                                         const bool & /* sup_sw */) {
  MS_LOG(INFO) << "Not support this pattern yet";
}

void OpSliceUtil::FillupSegmentSliceInfo(const CNodePtr & /* node */, OpCalcInfo & /* op_calc_info */,
                                         const bool & /* sup_sw */) {
  MS_LOG(INFO) << "Not support this pattern yet";
}

bool OpSliceUtil::SetElemWiseSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                       const bool &has_scalar, const bool &sup_sw, const bool &is_filter_dynamic) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  const auto ret = CheckElemwiseInputAndOutput(node, has_scalar);
  if (!ret) {
    MS_LOG(WARNING) << "Check ELEMENT_WISE input and output for node: " << node_name
                    << " failed, will not set slice info";
    return false;
  }

  // split every dim for default
  size_t split_size = GetOutputDeviceShapeForTbeBuild(node, 0).size();
  // do not set slice info for 5hd's last one dimension
  auto output0_format = GetOutputFormat(node, 0);
  // TODO(xulei): the formats list is not match
  std::set<std::string> five_dim_formats = {kOpFormat_NC1HWC0, kOpFormat_NDC1HWC0, kOpFormat_C1HWNCoC0,
                                            kOpFormat_NC1HWC0_C04};
  bool isFiveDimension = five_dim_formats.find(output0_format) != five_dim_formats.end();
  if (isFiveDimension) {
    if (split_size > kFiveDimOmitSplitSize) {
      split_size -= kFiveDimOmitSplitSize;
    } else {
      MS_LOG(WARNING) << "Split size of five dim node: " << node_name
                      << " is less or equal than 1, can not set slice info";
      return false;
    }
  }
  // do not set slice info for fragz's last two dimension
  // TODO(xulei): the formats list is not match
  std::set<std::string> fragz_formats = {kOpFormat_FRAC_NZ, kOpFormat_FRACTAL_Z, kOpFormat_FRACTAL_Z_C04};
  bool isFragz = fragz_formats.find(output0_format) != fragz_formats.end();
  if (isFragz) {
    if (split_size > kFragzOmitSplitSize) {
      split_size -= kFragzOmitSplitSize;
    } else {
      MS_LOG(WARNING) << "Split size of Fragz node: " << node_name
                      << " is less or equal than 2, can not set slice info";
      return false;
    }
  }

  // set slice info for every input and output of elemwise node
  for (size_t axis = 0; axis < split_size; ++axis) {
    if (is_filter_dynamic && IsInputDynamicDim(node, axis)) {
      MS_LOG(DEBUG) << "The " << axis << " axis of all inputs of node: " << node_name
                    << " is dynamic, can not set slice info for this axis";
    }
    auto axis_split_map = std::make_shared<AxisSplitMap>();
    MS_CHECK_TRUE_MSG(axis_split_map->Initialize(), false, "axis_split_map initialize failed");
    auto input_split_size = SetInputSplitInfo(node, axis_split_map, axis, has_scalar, sup_sw);
    auto output_split_size = SetOutputSplitInfo(node, axis_split_map, axis, has_scalar, sup_sw);
    if (input_split_size > 0 && output_split_size > 0) {
      (void)axis_split_maps.emplace_back(axis_split_map);
    }
  }
  return true;
}

bool OpSliceUtil::CheckElemwiseInputAndOutput(const CNodePtr &node, const bool &has_scalar) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  auto output_size = AnfUtils::GetOutputTensorNum(node);
  if (output_size != 1 && !has_scalar) {
    MS_LOG(WARNING) << "Output size of node: " << node_name << " is " << output_size << ", not equal to 1";
    return false;
  }
  auto input_size = AnfUtils::GetInputTensorNum(node);
  if (input_size == 0) {
    MS_LOG(WARNING) << "Node: " << node_name << " does not have any input";
    return false;
  }
  if (AnfUtils::GetOutputTensorNum(node) == 0) {
    MS_LOG(WARNING) << "Output of node: " << node_name << " is empty";
    return false;
  }
  auto dim_size = GetOutputDeviceShapeForTbeBuild(node, 0).size();
  if (dim_size == 0) {
    MS_LOG(WARNING) << "Dim size of output of node: " << node_name << " is 0, cannot set split info";
    return false;
  }
  // dim size of shape and format of all inputs and outputs should be the same
  auto output0_format = GetOutputFormat(node, 0);
  for (size_t i = 0; i < input_size; ++i) {
    auto format = GetInputFormat(node, i);
    if (format != output0_format) {
      MS_LOG(WARNING) << "Format of input " << i << " of node: " << node_name
                      << " is different from format of output 0, " << format << " vs " << output0_format;
      return false;
    }
    if (AnfUtils::IsDimUnknown(common::AnfAlgo::GetInputNode(node, i))) {
      continue;
    }
    auto input_dim_size = GetInputDeviceShapeForTbeBuild(node, i).size();
    if ((input_dim_size != 0 || !has_scalar) && (input_dim_size != dim_size)) {
      MS_LOG(WARNING) << "Dim size of input " << i << " of node: " << node_name << " is differnet from output 0 , "
                      << input_dim_size << " vs " << dim_size;
      return false;
    }
  }
  MS_LOG(DEBUG) << "Check ELEMENT_WISE input and output for node: " << node_name << " success";
  return true;
}

bool OpSliceUtil::SetElemWiseBroadcastSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  if (!CheckElemwiseBroadcastInputAndOutput(node)) {
    MS_LOG(WARNING) << "Check ELEMENT_WISE_BROADCAST input and output for node: " << node_name
                    << " failed, will not set slice info";
    return false;
  }
  auto input0_shape = GetInputDeviceShapeForTbeBuild(node, 0);
  auto input1_shape = GetInputDeviceShapeForTbeBuild(node, 1);
  auto &less_dim_shape = input0_shape;
  auto &more_dim_shape = input1_shape;
  size_t more_dim_index = 1;
  if (input0_shape.size() > input1_shape.size()) {
    std::swap(less_dim_shape, more_dim_shape);
    more_dim_index = 0;
  }
  const auto less_dim_size = less_dim_shape.size();
  const auto more_dim_size = more_dim_shape.size();
  const size_t dim_delta = more_dim_size - less_dim_size;
  std::vector<int64_t> broadcast_shape(dim_delta, 1);
  (void)broadcast_shape.insert(broadcast_shape.end(), less_dim_shape.begin(), less_dim_shape.end());
  // simulate boradcast dims and set split info when the axes are matched
  for (int64_t i = more_dim_size - 1; i >= 0; --i) {
    auto index = static_cast<size_t>(i);
    const auto &less_dim = broadcast_shape[index];
    const auto &more_dim = more_dim_shape[index];
    const bool is_splittable = (less_dim == more_dim && more_dim > 1);
    if (!is_splittable) {
      continue;
    }
    auto axis_split_map = std::make_shared<AxisSplitMap>();
    EmplaceInputSplitInfo(axis_split_map, more_dim_index, index, true);
    EmplaceInputSplitInfo(axis_split_map, 1 - more_dim_index, index - dim_delta, true);
    EmplaceOutputSplitInfo(axis_split_map, 0, index, true);
    (void)axis_split_maps.emplace_back(axis_split_map);
  }
  return true;
}

bool OpSliceUtil::CheckElemwiseBroadcastInputAndOutput(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  const auto input_size = AnfUtils::GetInputTensorNum(node);
  if (input_size != 2) {
    MS_LOG(WARNING) << "Input size of node: " << node_name << " must equal to 2, but " << input_size;
    return false;
  }
  const auto output_size = AnfUtils::GetOutputTensorNum(node);
  if (output_size != 1) {
    MS_LOG(WARNING) << "Output size of node: " << node_name << " must equal to 1, but " << output_size;
    return false;
  }
  if (common::AnfAlgo::IsScalarInput(node, 0) || common::AnfAlgo::IsScalarInput(node, 1)) {
    MS_LOG(WARNING) << "Inputs of node: " << node_name << " has scalar shape";
    return false;
  }
  const auto input0_dim_size = GetInputDeviceShapeForTbeBuild(node, 0).size();
  const auto input1_dim_size = GetInputDeviceShapeForTbeBuild(node, 1).size();
  if (input0_dim_size == input1_dim_size) {
    MS_LOG(WARNING) << "Dim sizes of inputs of node: " << node_name << " should not be same, got input[0]("
                    << input0_dim_size << ") vs input[1](" << input1_dim_size << ")";
    return false;
  }
  const auto more_dim_size = std::max(input0_dim_size, input1_dim_size);
  if (more_dim_size == 0) {
    MS_LOG(WARNING) << "Max dim sizes of inputs of node: " << node_name << " is 0";
    return false;
  }
  const auto output_dim_size = GetOutputDeviceShapeForTbeBuild(node, 0).size();
  if (more_dim_size != output_dim_size) {
    MS_LOG(WARNING) << "The max dim size of inputs of node: " << node_name
                    << " should match output dim size, got input(" << more_dim_size << ") vs output(" << output_dim_size
                    << ")";
    return false;
  }
  MS_LOG(DEBUG) << "Check ELEMENT_WISE_BROADCAST input and output for node: " << node_name << " success";
  return true;
}

bool OpSliceUtil::SetSlidingWindowSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                            const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  // split N dim
  auto axis_split_map_n = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_n, 0, 0, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_n, 0, 0, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_n);
  // split H dim
  auto axis_split_map_h = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_h, 0, kAxisHIndex, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_h, 0, kAxisHIndex, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_h);
  // split W dim
  auto axis_split_map_w = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_w, 0, kAxisWIndex, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_w, 0, kAxisWIndex, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_w);
  // split Cout dim
  auto axis_split_map_cout = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_cout, 1, 1, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_cout, 0, 1, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_cout);
  return true;
}

bool OpSliceUtil::SetSlidingWindowDeconvSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                                  const bool &sup_sw) {
  // same as SetSlidingWindowSliceInfo by now
  MS_EXCEPTION_IF_NULL(node);
  // split N dim
  auto axis_split_map_n = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_n, 0, 0, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_n, 0, 0, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_n);
  // split H dim
  auto axis_split_map_h = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_h, 0, kAxisHIndex, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_h, 0, kAxisHIndex, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_h);
  // split W dim
  auto axis_split_map_w = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_w, 0, kAxisWIndex, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_w, 0, kAxisWIndex, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_w);
  // split Cout dim
  auto axis_split_map_cout = std::make_shared<AxisSplitMap>();
  EmplaceInputSplitInfo(axis_split_map_cout, 1, 1, sup_sw);
  EmplaceOutputSplitInfo(axis_split_map_cout, 0, 1, sup_sw);
  (void)axis_split_maps.emplace_back(axis_split_map_cout);
  MS_LOG(INFO) << "Not support to set min_tbe_l1_space info yet";
  return true;
}

bool OpSliceUtil::SetCubeMatmulSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                         const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto input0_format = GetInputFormat(node, 0);
  if (input0_format == kOpFormat_NC1HWC0) {
    // split M dim
    auto axis_split_map_m = std::make_shared<AxisSplitMap>();
    EmplaceInputSplitInfo(axis_split_map_m, 0, 0, sup_sw);
    EmplaceOutputSplitInfo(axis_split_map_m, 0, 0, sup_sw);
    (void)axis_split_maps.emplace_back(axis_split_map_m);
    // split N dim
    // TODO(xulei): why split M and split N, output split info is same axis? both 0?
    auto axis_split_map_n = std::make_shared<AxisSplitMap>();
    EmplaceInputSplitInfo(axis_split_map_n, 1, 1, sup_sw);
    EmplaceOutputSplitInfo(axis_split_map_n, 0, 0, sup_sw);
    (void)axis_split_maps.emplace_back(axis_split_map_n);
    // TODO(xulei): the format is not same as fe
  } else if (input0_format == kOpFormat_FRAC_NZ) {
    // split M dim
    auto axis_split_map_m = std::make_shared<AxisSplitMap>();
    EmplaceInputSplitInfo(axis_split_map_m, 0, 1, sup_sw);
    EmplaceOutputSplitInfo(axis_split_map_m, 0, 0, sup_sw);
    (void)axis_split_maps.emplace_back(axis_split_map_m);
    // split N dim
    // TODO(xulei): why split M and split N, output split info is same axis? both 0?
    auto axis_split_map_n = std::make_shared<AxisSplitMap>();
    EmplaceInputSplitInfo(axis_split_map_n, 1, 0, sup_sw);
    EmplaceOutputSplitInfo(axis_split_map_n, 0, 0, sup_sw);
    (void)axis_split_maps.emplace_back(axis_split_map_n);
  } else {
    MS_LOG(DEBUG) << "The format of node: " << node->fullname_with_scope() << " is " << input0_format
                  << ", which is not supported";
    return false;
  }
  return true;
}

bool OpSliceUtil::SetCubeMatmulReduceInfo(const CNodePtr &node, std::vector<AxisReduceMapPtr> &axis_reduce_maps,
                                          const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto input0_format = GetInputFormat(node, 0);
  if (input0_format == kOpFormat_NC1HWC0) {
    auto axis_reduce_map = std::make_shared<AxisReduceMap>();
    EmplaceInputReduceInfo(axis_reduce_map, 0, 1, sup_sw);
    EmplaceInputReduceInfo(axis_reduce_map, 1, 0, sup_sw);
    EmplaceOutputReduceInfo(axis_reduce_map, 0, OpReduceType::REDUCE_ADD, false);
    (void)axis_reduce_maps.emplace_back(axis_reduce_map);
    // TODO(xulei): the format is not same as fe
  } else if (input0_format == kOpFormat_FRAC_NZ) {
    auto axis_reduce_map = std::make_shared<AxisReduceMap>();
    EmplaceInputReduceInfo(axis_reduce_map, 0, 0, sup_sw);
    EmplaceInputReduceInfo(axis_reduce_map, 1, 1, sup_sw);
    EmplaceOutputReduceInfo(axis_reduce_map, 0, OpReduceType::REDUCE_ADD, false);
    (void)axis_reduce_maps.emplace_back(axis_reduce_map);
  } else {
    MS_LOG(DEBUG) << "The format of node: " << node->fullname_with_scope() << " is " << input0_format
                  << ", which is not supported";
    return false;
  }
  return true;
}

bool OpSliceUtil::SetReduceSliceInfo(const CNodePtr &node, std::vector<AxisSplitMapPtr> &axis_split_maps,
                                     const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  auto reduced_axes = kernel::GetReduceAttrAxis(node);
  MS_LOG(DEBUG) << "The reduced axes of node: " << node->fullname_with_scope() << " is " << reduced_axes;
  if (!CheckReduceInputAndOutput(node)) {
    MS_LOG(WARNING) << "Check REDUCE input and output for node: " << node_name << " failed, will not set slice info";
    return false;
  }
  const auto input0_dim_size = GetInputDeviceShapeForTbeBuild(node, 0).size();
  const auto input0_format = GetInputFormat(node, 0);
  const auto clac_reduced_axes = ClacPositiveReducedAxes(reduced_axes, input0_dim_size, input0_format);
  const auto output0_dim_size = GetOutputDeviceShapeForTbeBuild(node, 0).size();
  const bool keep_dim = (input0_dim_size == output0_dim_size);
  size_t axes_count = 0;
  for (size_t axis = 0; axis < input0_dim_size; ++axis) {
    // do not split reduced axes, empty axes means recude all
    if (clac_reduced_axes.empty() || clac_reduced_axes.find(axis) != clac_reduced_axes.end()) {
      continue;
    }
    if (IsInputDynamicDim(node, axis)) {
      MS_LOG(DEBUG) << "The " << axis << " axis of all inputs of node: " << node_name
                    << " is dynamic, can not set slice info for this axis";
      continue;
    }
    auto axis_split_map = std::make_shared<AxisSplitMap>();
    const auto input_size = AnfUtils::GetInputTensorNum(node);
    for (size_t i = 0; i < input_size; ++i) {
      EmplaceInputSplitInfo(axis_split_map, i, axis, sup_sw);
    }
    EmplaceOutputSplitInfo(axis_split_map, keep_dim ? axis : axes_count, axis, sup_sw);
    ++axes_count;
    (void)axis_split_maps.emplace_back(axis_split_map);
  }
  return true;
}

bool OpSliceUtil::CheckReduceInputAndOutput(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  const auto node_name = node->fullname_with_scope();
  const auto input_size = AnfUtils::GetInputTensorNum(node);
  if (input_size == 0) {
    MS_LOG(WARNING) << "Input size of node: " << node_name << " is 0";
    return false;
  }
  const auto output_size = AnfUtils::GetOutputTensorNum(node);
  if (output_size != 1) {
    MS_LOG(WARNING) << "Output size of node: " << node_name << " should be 1, but got " << output_size;
    return false;
  }
  const auto input0_dim_size = GetInputDeviceShapeForTbeBuild(node, 0).size();
  if (input0_dim_size == 0) {
    MS_LOG(WARNING) << "The dim size of input 0 of node: " << node_name << " is 0";
    return false;
  }
  const auto output0_format = GetOutputFormat(node, 0);
  for (size_t i = 0; i < input_size; ++i) {
    const auto format = GetInputFormat(node, i);
    if (format != output0_format) {
      MS_LOG(WARNING) << "The format of input " << i << " of node: " << node_name << " is differnet from output, "
                      << format << " vs " << output0_format;
      return false;
    }
  }
  return true;
}

size_t OpSliceUtil::SetInputSplitInfo(const CNodePtr &node, const AxisSplitMapPtr &axis_split_map, const size_t &axis,
                                      const bool &has_scalar, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  auto input_size = AnfUtils::GetInputTensorNum(node);
  size_t count = 0;
  for (size_t i = 0; i < input_size; ++i) {
    auto shape = GetInputDeviceShapeForTbeBuild(node, i);
    if (shape.empty()) {
      MS_LOG(DEBUG) << "Dim size of input " << i << " of node: " << node->fullname_with_scope()
                    << " is zero, can not set split info";
      continue;
    }
    const bool is_scalar_dim = (has_scalar && axis < shape.size() && shape[axis] == 1);
    if (is_scalar_dim) {
      continue;
    }
    EmplaceInputSplitInfo(axis_split_map, i, axis, sup_sw);
    ++count;
  }
  return count;
}

size_t OpSliceUtil::SetOutputSplitInfo(const CNodePtr &node, const AxisSplitMapPtr &axis_split_map, const size_t &axis,
                                       const bool &has_scalar, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(node);
  auto output_size = AnfUtils::GetOutputTensorNum(node);
  size_t count = 0;
  for (size_t i = 0; i < output_size; ++i) {
    auto shape = GetOutputDeviceShapeForTbeBuild(node, i);
    if (shape.empty()) {
      MS_LOG(DEBUG) << "Dim size of output " << i << " of node: " << node->fullname_with_scope()
                    << " is 0, can not set split info";
      continue;
    }
    const bool is_scalar_dim = (has_scalar && axis < shape.size() && shape[axis] == 1);
    if (is_scalar_dim) {
      continue;
    }
    EmplaceOutputSplitInfo(axis_split_map, i, axis, sup_sw);
    ++count;
  }
  return count;
}

void OpSliceUtil::EmplaceInputSplitInfo(const AxisSplitMapPtr &axis_split_map, size_t input_idx,
                                        const size_t &input_axis, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(axis_split_map);
  if (axis_split_map->IsPtrNull()) {
    if (!axis_split_map->Initialize()) {
      return;
    }
  }
  auto split_info = GetInputSplitInfo(input_idx, input_axis, sup_sw);
  axis_split_map->AddInputSplitInfo(split_info);
}

void OpSliceUtil::EmplaceOutputSplitInfo(const AxisSplitMapPtr &axis_split_map, size_t output_idx,
                                         const size_t &output_axis, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(axis_split_map);
  if (axis_split_map->IsPtrNull()) {
    if (!axis_split_map->Initialize()) {
      return;
    }
  }
  auto split_info = GetOutputSplitInfo(output_idx, output_axis, sup_sw);
  axis_split_map->AddOutputSplitInfo(split_info);
}

void OpSliceUtil::EmplaceInputReduceInfo(const AxisReduceMapPtr &axis_reduce_map, size_t input_idx,
                                         const size_t &input_axis, const bool &sup_sw) {
  MS_EXCEPTION_IF_NULL(axis_reduce_map);
  if (axis_reduce_map->IsPtrNull()) {
    if (!axis_reduce_map->Initialize()) {
      return;
    }
  }
  auto reduce_info = GetInputReduceInfo(input_idx, input_axis, sup_sw);
  axis_reduce_map->AddInputReduceInfo(reduce_info);
}

void OpSliceUtil::EmplaceOutputReduceInfo(const AxisReduceMapPtr &axis_reduce_map, size_t output_idx,
                                          const OpReduceType &reduce_type, const bool &is_atomic) {
  MS_EXCEPTION_IF_NULL(axis_reduce_map);
  if (axis_reduce_map->IsPtrNull()) {
    if (!axis_reduce_map->Initialize()) {
      return;
    }
  }
  auto reduce_info = GetOutputReduceInfo(output_idx, reduce_type, is_atomic);
  axis_reduce_map->AddOutputReduceInfo(reduce_info);
}

InputSplitInfo OpSliceUtil::GetInputSplitInfo(size_t input_idx, const size_t &input_axis, const bool &sup_sw) {
  InputSplitInfo input_split_info;
  MS_EXCEPTION_IF_CHECK_FAIL(input_split_info.Initialize(), "input_split_info initialize failed");
  input_split_info.SetIndex(input_idx);
  std::vector<int64_t> split_axes;
  if (sup_sw) {
    (void)split_axes.emplace_back(input_axis);
  } else {
    split_axes.resize(input_axis + 1);
    std::iota(split_axes.begin(), split_axes.end(), 0);
  }
  input_split_info.SetAxis(split_axes);
  return input_split_info;
}

OutputSplitInfo OpSliceUtil::GetOutputSplitInfo(size_t output_idx, const size_t &output_axis, const bool &sup_sw) {
  OutputSplitInfo output_split_info;
  MS_EXCEPTION_IF_CHECK_FAIL(output_split_info.Initialize(), "output_split_info initialize failed");
  output_split_info.SetIndex(output_idx);
  std::vector<int64_t> split_axes;
  if (sup_sw) {
    (void)split_axes.emplace_back(output_axis);
  } else {
    split_axes.resize(output_axis + 1);
    std::iota(split_axes.begin(), split_axes.end(), 0);
  }
  output_split_info.SetAxis(split_axes);
  return output_split_info;
}

InputReduceInfo OpSliceUtil::GetInputReduceInfo(size_t input_idx, const size_t &input_axis, const bool &sup_sw) {
  InputReduceInfo input_reduce_info;
  MS_EXCEPTION_IF_CHECK_FAIL(input_reduce_info.Initialize(), "input_reduce_info initialize failed");
  input_reduce_info.SetIndex(input_idx);
  std::vector<int64_t> reduce_axes;
  if (sup_sw) {
    (void)reduce_axes.emplace_back(input_axis);
  } else {
    reduce_axes.resize(input_axis + 1);
    std::iota(reduce_axes.begin(), reduce_axes.end(), 0);
  }
  input_reduce_info.SetAxis(reduce_axes);
  return input_reduce_info;
}

OutputReduceInfo OpSliceUtil::GetOutputReduceInfo(size_t output_idx, const OpReduceType &reduce_type,
                                                  const bool &is_atomic) {
  OutputReduceInfo output_reduce_info;
  MS_EXCEPTION_IF_CHECK_FAIL(output_reduce_info.Initialize(), "output_reduce_info initialize failed");
  output_reduce_info.SetIndex(output_idx);
  output_reduce_info.SetReduceType(reduce_type);
  output_reduce_info.SetIsAtomic(is_atomic);
  return output_reduce_info;
}

bool OpSliceUtil::IsInputDynamicDim(const CNodePtr &node, size_t axis) {
  MS_EXCEPTION_IF_NULL(node);
  bool is_dynamic_dim = true;
  const auto input_size = AnfUtils::GetInputTensorNum(node);
  for (size_t i = 0; i < input_size; ++i) {
    if (AnfUtils::IsDimUnknown(common::AnfAlgo::GetInputNode(node, i))) {
      continue;
    }
    const auto shape = GetInputDeviceShapeForTbeBuild(node, i);
    if (shape[axis] < 0) {
      continue;
    }
    is_dynamic_dim = false;
  }
  return is_dynamic_dim;
}

std::string OpSliceUtil::GetOutputFormat(const CNodePtr &node, size_t output_idx) {
  MS_EXCEPTION_IF_NULL(node);
  const auto format = AnfAlgo::GetOutputFormat(node, output_idx);
  if (format != kOpFormat_DEFAULT) {
    return format;
  }
  const auto dim_size = GetOutputDeviceShapeForTbeBuild(node, output_idx).size();
  return dim_size == kNCHWShapeSize ? kOpFormat_NCHW : kOpFormat_ND;
}

std::string OpSliceUtil::GetInputFormat(const CNodePtr &node, size_t input_idx) {
  MS_EXCEPTION_IF_NULL(node);
  const auto format = AnfAlgo::GetInputFormat(node, input_idx);
  if (format != kOpFormat_DEFAULT) {
    return format;
  }
  const auto dim_size = GetInputDeviceShapeForTbeBuild(node, input_idx).size();
  return dim_size == kNCHWShapeSize ? kOpFormat_NCHW : kOpFormat_ND;
}

ShapeVector OpSliceUtil::GetOutputDeviceShapeForTbeBuild(const AnfNodePtr &node, size_t output_idx) {
  auto format = AnfAlgo::GetOutputFormat(node, output_idx);
  return AnfAlgo::GetOutputDeviceShapeForTbeBuild(node, output_idx, format);
}

ShapeVector OpSliceUtil::GetInputDeviceShapeForTbeBuild(const AnfNodePtr &node, size_t input_idx) {
  auto format = AnfAlgo::GetInputFormat(node, input_idx);
  return AnfAlgo::GetInputDeviceShapeForTbeBuild(node, input_idx, format);
}

std::set<size_t> OpSliceUtil::ClacPositiveReducedAxes(const std::vector<int64_t> &axes, size_t dim_size,
                                                      const std::string &format) {
  std::set<size_t> calc_axes;
  (void)std::transform(axes.begin(), axes.end(), std::inserter(calc_axes, calc_axes.begin()), [&dim_size](auto axis) {
    axis %= dim_size;
    if (axis < 0) {
      axis += dim_size;
    }
    return static_cast<size_t>(axis);
  });
  // add C0 reduced axis if format matched
  if (format == kOpFormat_NC1HWC0) {
    calc_axes.emplace(kReducedAxis);
  }
  return calc_axes;
}
}  // namespace mindspore::kernel
