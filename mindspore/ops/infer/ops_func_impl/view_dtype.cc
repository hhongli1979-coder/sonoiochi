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

#include "infer/ops_func_impl/view_dtype.h"
#include <vector>
#include <string>
#include <unordered_map>
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
ShapeArray ViewDtypeFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto &input = input_infos[kInputIndex0];
  if (input->IsDynamicRank()) {
    return {{abstract::TensorShape::kShapeRankAny}};
  }
  ShapeVector output_shape = input->GetShape();
  auto ori_type = input->GetType();
  auto target_dtype = static_cast<TypeId>(input_infos[kInputIndex1]->GetScalarValueWithCheck<int64_t>());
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
  auto ori_size = type_to_size_map.at(ori_type);
  auto target_size = type_to_size_map.at(target_dtype);
  if (ori_size % target_size == 0) {
    output_shape[last_dim] *=  (ori_size / target_size);
  } else if (target_size % ori_size == 0 && (output_shape[last_dim] % (target_size / ori_size)) == 0) {
    output_shape[last_dim] /= (target_size / ori_size);
  } else {
    MS_LOG(EXCEPTION) << "For Primitive View, self.size(-1) "<< output_shape[last_dim] << "must be divisible by the ratio between the element sizes of the dtypes. Got input dtype size " << ori_size << " and target dtype size " << target_size;
  }
  MS_LOG(WARNING) << "liuzihan debug view dtype infer shape " << output_shape;
  return {output_shape};
}

std::vector<TypeId> ViewDtypeFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_infos) const {


  auto target_dtype = static_cast<TypeId>(input_infos[kInputIndex1]->GetScalarValueWithCheck<int64_t>());
  // if (target_dtype != kNumberTypeFloat32 && target_dtype != kNumberTypeBFloat16) {
  //   MS_LOG(EXCEPTION) << "For Primitive View, only conversion between float32 and bfloat16 is supported currently";
  // }
  MS_LOG(WARNING) << "liuzihan debug infer view output dtype " << TypeIdToString(target_dtype);
  return {target_dtype};

  // if (type == kNumberTypeFloat32) {
  //   return {kNumberTypeBFloat16};
  // }
  // if (type == kNumberTypeBFloat16) {
  //   return {kNumberTypeFloat32};
  // }
  // MS_LOG(ERROR) << "only support float32 and bfloat16";
  // return {kNumberTypeFloat32};
}
}  // namespace ops
}  // namespace mindspore
