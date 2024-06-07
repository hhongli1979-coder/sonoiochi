
/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
#include <string>
#include <unordered_map>
#include "plugin/device/ascend/kernel/internal/internal_kernel_mod.h"
#include "ops/math_op_name.h"
#include "ops/nn_op_name.h"
#include "acl/acl_base.h"
#include "transform/acl_ir/acl_helper.h"

namespace mindspore {
namespace kernel {
namespace {
static const char k310PKey[] = "Ascend310P";

// unordered_map value vector<vector<size_t>> mean:
// the first vector is input_idx, the second is output_idx
static const std::unordered_map<std::string, std::vector<std::vector<size_t>>> kNzFormatOpsList = {
  {kMatMulOpName, {{0, 1}, {0}}},
  {kPagedAttentionOpName, {{0, 1, 2}, {0}}},
  {kFlashAttentionScoreOpName, {{0, 1, 2, 6}, {3}}},
  {kReshapeAndCacheOpName, {{2, 3}, {}}}};

// unordered_map mean:
// key is input_idx, value is special_format value
// ATTENTION_INPUT_QKV: ms_nd_shape{b, s, h} need convert to {b * s, h}, then transform nz format
// ATTENTION_INPUT_MASK: ms_nd_shape{b, 1, s, s} need convert to {b, 1, s, s}, then transform nz format
static const std::unordered_map<std::string, std::unordered_map<size_t, int64_t>> kSpecialNzFormatOpsList = {
  {kPagedAttentionOpName, {{0, internal::TransDataParam::ATTENTION_INPUT_QKV}}},
  {kFlashAttentionScoreOpName,
   {{0, internal::TransDataParam::ATTENTION_INPUT_QKV},
    {1, internal::TransDataParam::ATTENTION_INPUT_QKV},
    {2, internal::TransDataParam::ATTENTION_INPUT_QKV},
    {6, internal::TransDataParam::ATTENTION_INPUT_MASK}}}};

bool IsAscend310PSoc() {
  const char *soc_name_c = aclrtGetSocName();
  if (soc_name_c == nullptr) {
    return false;
  }
  std::string soc_name(soc_name_c);
  if (soc_name.find(k310PKey) != std::string::npos) {
    return true;
  }
  return false;
}
}  // namespace

void InternalKernelUtils::GetValidKernelBuildInfo(const AnfNodePtr &node, std::vector<std::string> *input_formats,
                                                  std::vector<std::string> *output_formats,
                                                  std::vector<std::string> *input_reshape_types,
                                                  std::vector<std::string> *output_reshape_types) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(input_formats);
  MS_EXCEPTION_IF_NULL(output_formats);
  MS_EXCEPTION_IF_NULL(input_reshape_types);
  MS_EXCEPTION_IF_NULL(output_reshape_types);

  input_formats->clear();
  output_formats->clear();
  input_reshape_types->clear();
  output_reshape_types->clear();

  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  size_t output_num = AnfUtils::GetOutputTensorNum(node);

  input_formats->assign(input_num, kOpFormat_DEFAULT);
  output_formats->assign(output_num, kOpFormat_DEFAULT);
  input_reshape_types->assign(input_num, "");
  output_reshape_types->assign(output_num, "");
  bool is_310p = IsAscend310PSoc();
  if (!is_310p) {
    return;
  }

  auto format_idx_iter = kNzFormatOpsList.find(AnfUtils::GetCNodeName(node));
  if (format_idx_iter != kNzFormatOpsList.end()) {
    auto input_nz_format_idx = format_idx_iter->second[0];
    auto output_nz_format_idx = format_idx_iter->second[1];
    for (const auto &input_idx : input_nz_format_idx) {
      input_formats->at(input_idx) = kOpFormat_FRAC_NZ;
    }
    for (const auto &output_idx : output_nz_format_idx) {
      output_formats->at(output_idx) = kOpFormat_FRAC_NZ;
    }
  }

  std::vector<size_t> special_inputs;
  std::vector<int64_t> special_format_inputs;
  for (size_t i = 0; i < input_num; ++i) {
    auto kernel_with_index = common::AnfAlgo::GetPrevNodeOutput(node, i);
    std::string input_format = AnfAlgo::GetOutputFormat(kernel_with_index.first, kernel_with_index.second);
    if ((!transform::AclHelper::CheckDefaultSupportFormat(input_format) ||
         !transform::AclHelper::CheckDefaultSupportFormat(input_formats->at(i))) &&
        input_format != input_formats->at(i)) {
      (void)special_inputs.emplace_back(i);
      // cur cnode has special format input
      auto special_format_iter = kSpecialNzFormatOpsList.find(AnfUtils::GetCNodeName(node));
      if (special_format_iter != kSpecialNzFormatOpsList.end()) {
        auto iter = special_format_iter->second.find(i);
        if (iter != special_format_iter->second.end()) {
          (void)special_format_inputs.emplace_back(iter->second);
        } else {
          (void)special_format_inputs.emplace_back(internal::TransDataParam::NORMAL);
        }
      }

      // input cnode has special format output: pa & fa output format is nz
      if (kernel_with_index.first->isa<CNode>()) {
        auto special_iter = kSpecialNzFormatOpsList.find(AnfUtils::GetCNodeName(kernel_with_index.first));
        if (special_iter != kSpecialNzFormatOpsList.end()) {
          (void)special_format_inputs.emplace_back(internal::TransDataParam::ATTENTION_INPUT_QKV);
        }
      }
    }
  }
  if (!special_inputs.empty()) {
    common::AnfAlgo::SetNodeAttr(kAttrAclSpecialInputFormat, MakeValue(special_inputs), node);
    if (!special_format_inputs.empty()) {
      common::AnfAlgo::SetNodeAttr(kAttrInternalSepcialFormat, MakeValue(special_format_inputs), node);
    }
  }
}

internal::TensorFormat InternalKernelUtils::ToInternalFormat(Format format) {
  switch (format) {
    case FRACTAL_NZ:
      return internal::TensorFormat::TENSOR_FORMAT_FRACTAL_NZ;
    default:
      // some op not support NCHW, NHWC, ... format, current return ND format
      return internal::TensorFormat::TENSOR_FORMAT_ND;
  }
}

int InternalKernelUtils::ToInternalOpId(std::string name) {
  if (ms_op_key_to_internel_op_id.find(name) != ms_op_key_to_internel_op_id.end()) {
    return ms_op_key_to_internel_op_id[name];
  }
  return -1;
}

internal::TensorDType InternalKernelUtils::ToInternalDType(TypeId type) {
  switch (type) {
    // float data type
    case kNumberTypeFloat16:
      return internal::TensorDType::TENSOR_DTYPE_FLOAT16;
    case kNumberTypeBFloat16:
      return internal::TensorDType::TENSOR_DTYPE_BF16;
    case kNumberTypeFloat32:
      return internal::TensorDType::TENSOR_DTYPE_FLOAT;
    case kNumberTypeDouble:
      return internal::TensorDType::TENSOR_DTYPE_DOUBLE;

    // int data type
    case kNumberTypeInt32:
      return internal::TensorDType::TENSOR_DTYPE_INT32;
    case kNumberTypeUInt32:
      return internal::TensorDType::TENSOR_DTYPE_UINT32;
    case kNumberTypeInt16:
      return internal::TensorDType::TENSOR_DTYPE_INT16;
    case kNumberTypeUInt16:
      return internal::TensorDType::TENSOR_DTYPE_UINT16;
    case kNumberTypeInt8:
      return internal::TensorDType::TENSOR_DTYPE_INT8;
    case kNumberTypeUInt8:
      return internal::TensorDType::TENSOR_DTYPE_INT8;
    case kNumberTypeInt64:
      return internal::TensorDType::TENSOR_DTYPE_INT64;
    case kNumberTypeUInt64:
      return internal::TensorDType::TENSOR_DTYPE_UINT64;

    // complex data type
    case kNumberTypeComplex64:
      return internal::TensorDType::TENSOR_DTYPE_COMPLEX64;
    case kNumberTypeComplex128:
      return internal::TensorDType::TENSOR_DTYPE_COMPLEX128;

    // other data type
    case kNumberTypeBool:
      return internal::TensorDType::TENSOR_DTYPE_BOOL;
    case kObjectTypeString:
      return internal::TensorDType::TENSOR_DTYPE_STRING;
    default:
      return internal::TensorDType::TENSOR_DTYPE_UNDEFINED;
  }
}

void InternalKernelUtils::ToInternalTensor(internal::Tensor *internal_tensor, const KernelTensor *kernel_tensor) {
  internal_tensor->desc.format = ToInternalFormat(kernel_tensor->format());
  internal_tensor->desc.dtype = ToInternalDType(kernel_tensor->dtype_id());
  if (kernel_tensor->GetShapeVector().size() == kDim0) {
    internal_tensor->desc.dims = {kDim1};
  } else {
    internal_tensor->desc.dims = internal::VecToSVec<int64_t>(kernel_tensor->GetShapeVector());
  }

  internal_tensor->data = kernel_tensor->device_ptr();
}

internal::DeviceRawBuf InternalKernelUtils::ToDeviceRawBuf(const KernelTensor *kernel_tensor) {
  return internal::DeviceRawBuf{kernel_tensor->size(), kernel_tensor->device_ptr()};
}
}  // namespace kernel
}  // namespace mindspore
