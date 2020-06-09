/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "kernel/kernel_filter.h"
#include "session/anf_runtime_algorithm.h"
#include "kernel/tbe/tbe_adapter.h"
#include "kernel/tbe/tbe_kernel_build.h"
#include "kernel/tbe/tbe_python_funcs.h"
#include "kernel/common_utils.h"
namespace mindspore {
namespace kernel {
namespace {
constexpr auto kTypeInt32 = "Int32";
std::vector<size_t> GetReduceAttrAxis(const CNodePtr &node) {
  auto primitive = AnfAlgo::GetCNodePrimitive(node);
  std::vector<size_t> result;
  std::vector<int> reduce_list;
  auto shape_size = AnfAlgo::GetOutputInferShape(node, 0).size();
  auto axis = primitive->GetAttr(kAttrAxis);
  auto type = axis->type();
  if (type->ToString() == kTypeInt32) {
    reduce_list.emplace_back(GetValue<int>(axis));
  } else {
    reduce_list = GetValue<std::vector<int>>(axis);
  }
  for (auto reduce_axis : reduce_list) {
    if (reduce_axis < 0) {
      result.emplace_back(reduce_axis + shape_size);
    } else {
      result.emplace_back(reduce_axis);
    }
  }
  return result;
}

bool IsShapeMatchFormat(const std::vector<size_t> &shape, const std::string &format) {
  // if format is default, it remarkes support all format
  if (kOpFormatList.find(format) == kOpFormatList.end()) {
    MS_LOG(EXCEPTION) << "Got the unknown format " << format;
  }
  if (format == kOpFormat_DEFAULT) {
    return true;
  }
  if (format == kOpFormat_NDHWC && shape.size() != kShape5dDims) {
    return true;
  }
  // if shape size is 0, the shape will be a scalar
  if (shape.empty()) {
    return true;
  }
  if (shape.size() > kShape4dDims) {
    MS_LOG(INFO) << "Shape dims is not 4d & foramt " << format << " is not default ";
    return false;
  }
  if (format == kOpFormat_FRAC_NZ && shape.size() < 2) {
    MS_LOG(INFO) << "FracZ's shape cannot less than 2d ";
    return false;
  }
  return true;
}

bool CheckBroadcastFor5HDAndFracZAnd6HD(const CNodePtr &kernel_node, kernel::KernelBuildInfo &kernel_build_info,
                                        bool has_scalar) {
  string pre_output_format = AnfAlgo::GetPrevNodeOutputFormat(kernel_node, 0);
  std::vector<size_t> first_shape;
  bool is_supported = true;
  for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(kernel_node); ++index) {
    if (kernel_build_info.GetInputFormat(index) == kOpFormat_FRAC_NZ ||
        kernel_build_info.GetInputFormat(index) == kOpFormat_DEFAULT) {
      continue;
    }
    if (first_shape.empty()) {
      first_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index);
    }
    auto shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index);
    if (has_scalar && !AnfAlgo::IsScalarInput(kernel_node, index)) {
      if (shape.size() != kShape4dDims || shape[Axis::C] % 16 != 0) {
        is_supported = false;
      }
    } else {
      if (shape.size() != kShape4dDims || first_shape[kShape1dDims] != shape[kShape1dDims]) {
        is_supported = false;
      }
    }
  }
  if (!is_supported) {
    MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << "because the node"
                 << kernel_node->DebugString() << "'s shape is not equal 4,or the shape of axis c is not 16's multiple";
  }
  return is_supported;
}

bool CheckBoradcastForFracNZ(const CNodePtr &kernel_node, kernel::KernelBuildInfo &kernel_build_info, bool has_scalar) {
  std::vector<size_t> first_shape;
  for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(kernel_node); ++index) {
    if (index == 0) {
      first_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index);
    }
    auto shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index);
    auto format = kernel_build_info.GetInputFormat(index);
    if (format != kOpFormat_FRAC_NZ) {
      continue;
    }
    if (!AnfAlgo::IsScalarInput(kernel_node, index) && shape.size() < kShape2dDims) {
      MS_LOG(INFO) << "input not scalar and shape size is less than 2d not support kernel ["
                   << kernel_build_info.ToString();
      return false;
    }
    if (has_scalar) {
      if (!AnfAlgo::IsScalarInput(kernel_node, index)) {
        if (shape[shape.size() - 1] % 16 != 0 || shape[shape.size() - 2] % 16 != 0) {
          MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << "because the node's "
                       << kernel_node->DebugString()
                       << "has a scalar input but output the last two shape is not 16's multiple ";
          return false;
        }
      }
    } else {
      if ((first_shape[first_shape.size() - 1] != shape[shape.size() - 1]) ||
          (first_shape[first_shape.size() - 2] != shape[shape.size() - 2])) {
        MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << "because the node's "
                     << kernel_node->DebugString() << "last two shape's dimensionality is not equal!";
        return false;
      }
    }
  }
  return true;
}

std::string GetSpecialFormatInKernelBuildInfo(kernel::KernelBuildInfo &kernel_build_info) {
  std::string first_special_format;
  for (size_t index = 0; index < kernel_build_info.GetInputNum(); ++index) {
    if (kernel_build_info.GetInputFormat(index) != kOpFormat_DEFAULT) {
      continue;
    }
    if (first_special_format.empty()) {
      first_special_format = kernel_build_info.GetInputFormat(index);
    }
    if (first_special_format != kernel_build_info.GetInputFormat(index)) {
      MS_LOG(EXCEPTION) << kernel_build_info.ToString() << " is invalid kernel build info for broadcast or reduce!";
    }
  }
  return first_special_format;
}

bool CheckBroadcast(const CNodePtr &anf_node, kernel::KernelBuildInfo &kernel_build_info) {
  bool has_scalar = false;
  auto check_shape_function = [](const CNodePtr &node, const kernel::KernelBuildInfo &kernel_build_info,
                                 bool *has_scalar) -> bool {
    MS_EXCEPTION_IF_NULL(has_scalar);
    std::vector<size_t> first_shape;
    for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(node); ++index) {
      *has_scalar = ((*has_scalar) || AnfAlgo::IsScalarInput(node, index));
      if (index == 0) {
        first_shape = AnfAlgo::GetPrevNodeOutputInferShape(node, index);
      } else {
        auto shape = AnfAlgo::GetPrevNodeOutputInferShape(node, index);
        if (!kernel::IsSameShape(shape, first_shape)) {
          return false;
        }
      }
    }
    return true;
  };
  // if the shape is equal is support all format
  if (check_shape_function(anf_node, kernel_build_info, &has_scalar)) {
    return true;
  }
  std::string first_special_format = GetSpecialFormatInKernelBuildInfo(kernel_build_info);
  if (first_special_format.empty()) {
    return true;
  }
  return first_special_format == kOpFormat_FRAC_NZ
           ? CheckBoradcastForFracNZ(anf_node, kernel_build_info, has_scalar)
           : CheckBroadcastFor5HDAndFracZAnd6HD(anf_node, kernel_build_info, has_scalar);
}

bool CheckReduceSupportedFor5HDAndFracZAnd6HD(const CNodePtr &kernel_node, kernel::KernelBuildInfo &kernel_build_info) {
  auto keep_dims = AnfAlgo::GetNodeAttr<bool>(kernel_node, kAttrKeepDims);
  bool is5d = false;
  if (keep_dims) {
    MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << " because the node "
                 << kernel_node->DebugString() << "'s keep dims's attr is true";
    return false;
  }
  for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(kernel_node); ++index) {
    if (AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index).size() != kShape4dDims) {
      MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << " because the node "
                   << kernel_node->DebugString() << "'s keep dims's attr is false ,but the shape size is not equal 4!";
      return false;
    }
    if (kernel_build_info.GetInputFormat(index) == kOpFormat_NC1HWC0) {
      is5d = true;
    }
    if (kernel_build_info.GetInputFormat(index) == kOpFormat_FRAC_NZ) {
      return true;
    }
  }
  auto axis = GetReduceAttrAxis(kernel_node);
  std::string log_str;
  bool result = false;
  if (is5d) {
    result = std::any_of(axis.begin(), axis.end(), [](size_t ax) { return ax == Axis::C; });
    log_str = "C Axis";
  } else {
    result = std::any_of(axis.begin(), axis.end(), [](size_t ax) { return (ax == Axis::C || ax == Axis::N); });
    log_str = "N Axis or C Axis";
  }
  MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << " because the node "
               << kernel_node->DebugString() << "'s keep dims's attr is false ,but the reduce axis is" << log_str;
  return result;
}

bool CheckReduceSupportedFracnz(const CNodePtr &kernel_node, kernel::KernelBuildInfo &kernel_build_info) {
  auto axis = GetReduceAttrAxis(kernel_node);
  for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(kernel_node); ++index) {
    if (kernel_build_info.GetInputFormat(index) != kOpFormat_FRAC_NZ) {
      return true;
    }
    auto shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index);
    if (shape.size() < kShape2dDims) {
      MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << " because the node "
                   << kernel_node->DebugString() << "'s shape size is less than 2";
      return false;
    }
    for (auto reduce_axis : axis) {
      if (reduce_axis >= (shape.size() - 2)) {
        MS_LOG(INFO) << "Filter the broadcast kernel info " << kernel_build_info.ToString() << " because the node "
                     << kernel_node->DebugString() << "'s shape is will be reduceing at last two shape dims";
        return false;
      }
    }
  }
  return true;
}

bool CheckReduceSupported(const CNodePtr &kernel_node, kernel::KernelBuildInfo &kernel_build_info) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::string first_special_format = GetSpecialFormatInKernelBuildInfo(kernel_build_info);
  return first_special_format == kOpFormat_FRAC_NZ
           ? CheckReduceSupportedFracnz(kernel_node, kernel_build_info)
           : CheckReduceSupportedFor5HDAndFracZAnd6HD(kernel_node, kernel_build_info);
}

bool FilterCommonRules(const CNodePtr &kernel_node, kernel::KernelBuildInfo &kernel_build_info) {
  const size_t kCAxis = 1;
  for (size_t index = 0; index < kernel_build_info.GetOutputNum(); ++index) {
    auto output_shape = AnfAlgo::GetOutputInferShape(kernel_node, index);
    if (kernel_build_info.GetOutputFormat(index) == kOpFormat_FRACTAL_Z_C04) {
      if (output_shape.size() != kShape4dDims || output_shape[kCAxis] > 4) {
        MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString()
                     << "cause the input format is fracZC04";
        return false;
      }
      MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString() << "cause the input format is fracZC04";
      return false;
    }
    if (!IsShapeMatchFormat(output_shape, kernel_build_info.GetOutputFormat(index))) {
      MS_LOG(INFO) << "Due to the format is " << kernel_build_info.GetOutputFormat(index) << " but the shape size is "
                   << output_shape.size() << " filtered kernel info";
      MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString();
      return false;
    }
  }
  for (size_t index = 0; index < kernel_build_info.GetInputNum(); ++index) {
    auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, index);
    if (!IsShapeMatchFormat(input_shape, kernel_build_info.GetInputFormat(index))) {
      MS_LOG(INFO) << "Due to the format is " << kernel_build_info.GetInputFormat(index) << " but the shape size is "
                   << input_shape.size() << " filtered kernel info";
      MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString();
      return false;
    }
    if (kernel_build_info.GetInputFormat(index) == kOpFormat_FRACTAL_Z_C04) {
      if (input_shape.size() != kShape4dDims || input_shape[kCAxis] > 4) {
        MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString()
                     << "cause the input format is fracZC04";
        return false;
      }
      MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString() << "cause the input format is fracZC04";
      return false;
    }
  }
  if (AnfAlgo::GetCNodeName(kernel_node) == prim::kPrimCast->name()) {
    if (AnfAlgo::GetOutputInferDataType(kernel_node, 0) != kernel_build_info.GetOutputDeviceType(0) ||
        AnfAlgo::GetPrevNodeOutputInferDataType(kernel_node, 0) != kernel_build_info.GetInputDeviceType(0)) {
      MS_LOG(INFO) << "filter the kernel info " << kernel_build_info.ToString()
                   << "cause the cast kernel dtype is not matched!";
      return false;
    }
  }
  return true;
}
}  // namespace

void KernelFilter::FilterKernelInfoByTbeCheckSupported(const CNodePtr &anf_node,
                                                       KernelBuildInfoPtrList *kernel_info_list) const {
  MS_EXCEPTION_IF_NULL(anf_node);
  std::string op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = kernel::OpLib::FindOp(op_name, OpImplyType::kTBE);
  if (op_info_ptr == nullptr) {
    return;
  }
  const std::vector<std::string> kCheckSupportopName = {prim::kPrimMatMul->name(),
                                                        prim::kPrimBatchMatMul->name(),
                                                        prim::kPrimPack->name(),
                                                        prim::kPrimCast->name(),
                                                        prim::kPrimTopK->name(),
                                                        prim::kPrimGatherNd->name(),
                                                        prim::kPrimUnsortedSegmentMin->name(),
                                                        prim::kPrimUnsortedSegmentProdD->name()};
  MS_EXCEPTION_IF_NULL(kernel_info_list);
  KernelBuildInfoPtrList filtered_kernel_info_list;
  auto iter = std::find(kCheckSupportopName.begin(), kCheckSupportopName.end(), op_name);
  if (iter == kCheckSupportopName.end()) {
    MS_LOG(DEBUG) << "Op " << op_name << "this op does not need to check op supported.";
    return;
  }
  for (const auto &select_kernel_build_info : *kernel_info_list) {
    MS_EXCEPTION_IF_NULL(select_kernel_build_info);
    // replace kernel_info with current kernel info
    auto ori_select_kernel_info = AnfAlgo::GetSelectKernelBuildInfo(anf_node);
    AnfAlgo::SetSelectKernelBuildInfo(select_kernel_build_info, anf_node.get());

    nlohmann::json kernel_json;
    TbeKernelJsonCreator creator(CHECK_SUPPORTED);
    bool ret = creator.GenTbeSingleKernelJson(anf_node, &kernel_json);
    if (!ret) {
      MS_LOG(DEBUG) << "GenTbeSingleKernelJson failed";
      AnfAlgo::SetSelectKernelBuildInfo(ori_select_kernel_info, anf_node.get());
      MS_LOG(INFO) << " failed to gen tbe single kernel json filtered kernel " << select_kernel_build_info;
      continue;
    }
    ret = TbePythonFuncs::CheckSupported(kernel_json);
    AnfAlgo::SetSelectKernelBuildInfo(ori_select_kernel_info, anf_node.get());
    if (ret) {
      filtered_kernel_info_list.push_back(select_kernel_build_info);
    } else {
      MS_LOG(INFO) << "CheckSupported failed filtered kernel info " << select_kernel_build_info->ToString();
    }
  }
  kernel_info_list->clear();
  std::copy(filtered_kernel_info_list.begin(), filtered_kernel_info_list.end(), std::back_inserter(*kernel_info_list));
}

void KernelFilter::FilterKernelInfoByCommonRules(const CNodePtr &anf_node,
                                                 KernelBuildInfoPtrList *kernel_info_list) const {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(kernel_info_list);
  KernelBuildInfoPtrList filtered_kernel_info_list;
  for (const auto &kernel_build_info : *kernel_info_list) {
    if (FilterCommonRules(anf_node, *kernel_build_info)) {
      filtered_kernel_info_list.push_back(kernel_build_info);
    }
  }
  kernel_info_list->clear();
  std::copy(filtered_kernel_info_list.begin(), filtered_kernel_info_list.end(), std::back_inserter(*kernel_info_list));
}

void KernelFilter::FilterKernelInfoByInputAndOutputSize(const CNodePtr &anf_node,
                                                        KernelBuildInfoPtrList *kernel_info_list) const {
  MS_EXCEPTION_IF_NULL(anf_node);
  std::vector<std::shared_ptr<kernel::KernelBuildInfo>> filtered_list;
  (void)std::copy_if(kernel_info_list->begin(), kernel_info_list->end(), std::back_inserter(filtered_list),
                     [anf_node](const std::shared_ptr<kernel::KernelBuildInfo> &kernel_build_info) {
                       if (AnfAlgo::GetOutputTensorNum(anf_node) == kernel_build_info->GetOutputNum() &&
                           AnfAlgo::GetInputTensorNum(anf_node) == kernel_build_info->GetInputNum()) {
                         return true;
                       } else {
                         MS_LOG(INFO) << "Filtered kernel info the node input size ["
                                      << AnfAlgo::GetInputTensorNum(anf_node) << "] kernel's input size ["
                                      << kernel_build_info->GetInputNum() << "] Output node size ["
                                      << AnfAlgo::GetOutputTensorNum(anf_node) << "] Output kernel size ["
                                      << kernel_build_info->GetOutputNum() << "] does not matched!";
                         return false;
                       }
                     });
  kernel_info_list->clear();
  std::copy(filtered_list.begin(), filtered_list.end(), std::back_inserter(*kernel_info_list));
}

void KernelFilter::FilterKernelInfoByBroadCastRules(const CNodePtr &anf_node,
                                                    KernelBuildInfoPtrList *kernel_info_list) const {
  MS_EXCEPTION_IF_NULL(anf_node);
  std::string op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = kernel::OpLib::FindOp(op_name, OpImplyType::kTBE);
  if (op_info_ptr == nullptr) {
    return;
  }
  KernelBuildInfoPtrList after_filter_broadcast_info_list;
  if (op_info_ptr->op_pattern() == OpPattern::kBroadcastPattern) {
    for (const auto &kernel_build_info : *kernel_info_list) {
      if (!CheckBroadcast(anf_node, *kernel_build_info)) {
        continue;
      }
      after_filter_broadcast_info_list.push_back(kernel_build_info);
    }
    kernel_info_list->clear();
    std::copy(after_filter_broadcast_info_list.begin(), after_filter_broadcast_info_list.end(),
              std::back_inserter(*kernel_info_list));
  }
}

void KernelFilter::FilterKernelInfoByReduceRules(const CNodePtr &anf_node,
                                                 KernelBuildInfoPtrList *kernel_info_list) const {
  MS_EXCEPTION_IF_NULL(anf_node);
  std::string op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = kernel::OpLib::FindOp(op_name, OpImplyType::kTBE);
  if (op_info_ptr == nullptr) {
    return;
  }

  KernelBuildInfoPtrList after_filter_reduce_info_list;
  if (op_info_ptr->op_pattern() == OpPattern::kReducePattern) {
    for (const auto &kernel_build_info : *kernel_info_list) {
      if (!CheckReduceSupported(anf_node, *kernel_build_info)) {
        continue;
      }
      after_filter_reduce_info_list.push_back(kernel_build_info);
    }
    kernel_info_list->clear();
    std::copy(after_filter_reduce_info_list.begin(), after_filter_reduce_info_list.end(),
              std::back_inserter(*kernel_info_list));
  }
}

void KernelFilter::FilterKernelInfo(const CNodePtr &cnode, KernelBuildInfoPtrList *kernel_info_list) const {
  FilterKernelInfoByCommonRules(cnode, kernel_info_list);
  FilterKernelInfoByInputAndOutputSize(cnode, kernel_info_list);
}

void KernelFilter::FilterTbeKernelInfo(const CNodePtr &cnode, KernelBuildInfoPtrList *kernel_info_list) const {
  FilterKernelInfo(cnode, kernel_info_list);
  FilterKernelInfoByInputAndOutputSize(cnode, kernel_info_list);
  FilterKernelInfoByTbeCheckSupported(cnode, kernel_info_list);
  FilterKernelInfoByBroadCastRules(cnode, kernel_info_list);
  FilterKernelInfoByReduceRules(cnode, kernel_info_list);
}
}  // namespace kernel
}  // namespace mindspore
