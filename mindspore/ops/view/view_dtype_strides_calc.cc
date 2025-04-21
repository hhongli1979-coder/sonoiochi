/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
ShapeVector update_shape(const ShapeVector &input_shape, const TypeId ori_dtype, const TypeId target_dtype) {
  ShapeVector output_shape = input_shape;
  auto last_dim = output_shape.size() - 1;
  static const std::unordered_map<TypeId, int> type_to_size_map = {
    {kNumberTypeInt, 32},
    {kNumberTypeInt8, 8},
    {kNumberTypeInt16, 16},
    {kNumberTypeInt32, 32},
    {kNumberTypeInt64, 64},
    {kNumberTypeUInt, 32},
    {kNumberTypeUInt8, 8},
    {kNumberTypeUInt16, 16},
    {kNumberTypeUInt32, 32},
    {kNumberTypeUInt64, 64},
    {kNumberTypeFloat, 32},
    {kNumberTypeFloat16, 16},
    {kNumberTypeFloat32, 32},
    {kNumberTypeFloat64, 64},
    {kNumberTypeBFloat16, 16},
    {kNumberTypeDouble, 64},
    {kNumberTypeComplex, 64},
    {kNumberTypeComplex64, 64},
    {kNumberTypeComplex128, 128}
  };
  auto ori_size = type_to_size_map.at(ori_dtype);
  auto target_size = type_to_size_map.at(target_dtype);
  if (ori_size % target_size == 0) {
    output_shape[last_dim] *=  (ori_size / target_size);
  } else if (target_size % ori_size == 0 && (output_shape[last_dim] % (target_size / ori_size)) == 0) {
    output_shape[last_dim] /= (target_size / ori_size);
  } else {
    MS_LOG(EXCEPTION) << "For Primitive View, self.size(-1) "<< output_shape[last_dim] << "must be divisible by the ratio between the element sizes of the dtypes. Got input dtype size " << ori_size << " and target dtype size " << target_size;
  }
  MS_LOG(WARNING) << "liuzihan debug infer shape " << output_shape;
  return output_shape;
}

TensorStorageInfoPtrList ViewDtypeStridesCalc(const OldTensorInfoPtr old_tensor_info, const TypeId ori_dtype, const TypeId target_dtype) {
  MS_LOG(WARNING) << "liuzihan debug strides calc";
  const auto &old_shape = old_tensor_info->old_shape;
  auto storage_offset = old_tensor_info->old_offset;

  const auto new_shape = update_shape(old_shape, ori_dtype, target_dtype);
  const auto new_strides = GetOriStrides(new_shape);
  // const auto new_shape = old_shape;
  // const auto new_strides = GetOriStrides(new_shape);
  // auto new_storage_info =
  //   std::make_shared<TensorStorageInfo>(new_shape, new_strides, storage_offset, old_tensor_info->ori_shape,
  //                                       old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, storage_offset, new_shape,
                                        new_strides, IsContiguous(new_shape, new_strides));
  return {new_storage_info};
}

TensorStorageInfoPtrList ViewDtypeCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  auto input_tensor = inputs[kInputIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto ori_storage_info = input_tensor->storage_info();
  if (ori_storage_info != nullptr && !ori_storage_info->is_contiguous) {
    MS_LOG(EXCEPTION) << "input tensor:" << input_tensor->ToString()
                      << " is not contiguous, storage info:" << ori_storage_info->ToString();
  }

  auto src_dtpe = static_cast<TypeId>(input_tensor->data_type_c());
  auto target_dtype = static_cast<TypeId>(GetValue<int64_t>(inputs[kInputIndex1]));
  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  return ViewDtypeStridesCalc(old_tensor_info, src_dtpe, target_dtype);
}
}  // namespace mindspore::ops
