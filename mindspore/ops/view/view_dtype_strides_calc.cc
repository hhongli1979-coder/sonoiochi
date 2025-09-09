/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "view/view_dtype_strides_calc.h"
#include <vector>
#include <memory>

namespace mindspore::ops {
constexpr size_t kFloat32Size = 4;
constexpr size_t kFloat64Size = 8;
constexpr size_t kComplex64Size = 8;
constexpr size_t kComplex128Size = 16;
static const std::map<TypeId, size_t> kDtypeToSizeMap = {
  {TypeId::kNumberTypeBool, sizeof(bool)},        {TypeId::kNumberTypeInt8, sizeof(int8_t)},
  {TypeId::kNumberTypeInt16, sizeof(int16_t)},    {TypeId::kNumberTypeInt32, sizeof(int32_t)},
  {TypeId::kNumberTypeInt64, sizeof(int64_t)},    {TypeId::kNumberTypeUInt8, sizeof(uint8_t)},
  {TypeId::kNumberTypeUInt16, sizeof(uint16_t)},  {TypeId::kNumberTypeUInt32, sizeof(uint32_t)},
  {TypeId::kNumberTypeUInt64, sizeof(uint64_t)},  {TypeId::kNumberTypeFloat16, sizeof(float16)},
  {TypeId::kNumberTypeFloat32, kFloat32Size},     {TypeId::kNumberTypeFloat64, kFloat64Size},
  {TypeId::kNumberTypeInt, sizeof(int)},          {TypeId::kNumberTypeBFloat16, sizeof(bfloat16)},
  {TypeId::kNumberTypeComplex64, kComplex64Size}, {TypeId::kNumberTypeComplex128, kComplex128Size}};

size_t GetDtypeSize(TypeId type) {
  auto iter = kDtypeToSizeMap.find(type);
  if (iter == kDtypeToSizeMap.end()) {
    MS_LOG(EXCEPTION) << "Unsupported data type " << type;
  }
  return iter->second;
}

BasicCalcResult ViewDtypeBasicTypeCalc(const PrimitivePtr &prim, const tensor::TensorPtr &input_tensor, 
                                       const int64_t &dtype) {
  MS_EXCEPTION_IF_NULL(input_tensor);

  TypeId old_dtype = input_tensor->data_type();
  TypeId new_dtype = static_cast<TypeId>(dtype);

  if (old_dtype == new_dtype) {
    auto old_tensor_info = input_tensor->storage_info();
    MS_EXCEPTION_IF_NULL(old_tensor_info);
    return {old_tensor_info, new_dtype};
  }

  int64_t old_element_size = GetTypeSize(old_dtype);
  int64_t new_element_size = GetTypeSize(new_dtype);

  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  MS_EXCEPTION_IF_NULL(old_tensor_info);

  const auto &old_shape = old_tensor_info->old_shape;
  const auto &old_strides = old_tensor_info->old_strides;
  int64_t old_offset = old_tensor_info->old_offset;
  const auto &ori_shape = old_tensor_info->ori_shape;
  const auto &ori_strides = old_tensor_info->ori_strides;

  if (old_element_size == new_element_size) {
    return {std::make_shared<TensorStorageInfo>(old_shape, old_strides, old_offset, ori_shape, ori_strides,
                                                IsContiguous(old_shape, old_strides)), new_dtype};
  }

  if (old_shape.empty()) {
    MS_EXCEPTION(ValueError) << "Cannot view 0-dimensional tensor as different dtype with different element size";
  }

  std::vector<int64_t> new_shape = old_shape;
  std::vector<int64_t> new_strides = old_strides;
  int64_t new_offset = old_offset;
  std::vector<int64_t> new_ori_shape = ori_shape;
  std::vector<int64_t> new_ori_strides = ori_strides;

  if (old_element_size > new_element_size) {
    int64_t size_ratio = old_element_size / new_element_size;

    new_shape[new_shape.size() - 1] *= size_ratio;
    for (size_t i = 0; i < new_strides.size(); ++i) {
      new_strides[i] *= size_ratio;
    }
    new_offset *= size_ratio;
  } else {
    int64_t size_ratio = new_element_size / old_element_size;

    if (new_shape.back() % size_ratio != 0) {
      MS_EXCEPTION(ValueError) << "Last dimension must be divisible by " << size_ratio
                               << " for dtype conversion, but got " << new_shape.back();
    }

    if (new_offset % size_ratio != 0) {
      MS_EXCEPTION(ValueError) << "Storage offset must be divisible by " << size_ratio
                               << " for dtype conversion, but got " << new_offset;
    }

    new_shape[new_shape.size() - 1] /= size_ratio;
    for (size_t i = 0; i < new_strides.size(); ++i) {
      new_strides[i] /= size_ratio;
    }
    new_offset /= size_ratio;
  }

  bool is_contiguous = IsContiguous(new_shape, new_strides);
  auto new_tensor_info = std::make_shared<TensorStorageInfo>(new_shape, new_strides, new_offset,
                                                             new_ori_shape, new_ori_strides, is_contiguous);
  return {new_tensor_info, new_dtype};
}
}  // namespace mindspore::ops
