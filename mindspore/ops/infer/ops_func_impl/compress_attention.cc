/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/compress_attention.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "ir/tensor.h"
#include "ir/type.h"

namespace mindspore {
namespace ops {

std::vector<ShapeVector> CompressAttentionInferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  
  auto query_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShape())[kShape];
  auto key_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShape())[kShape];
  auto value_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->GetShape())[kShape];
  
  // 验证输入形状一致性
  if (query_shape != key_shape || key_shape != value_shape) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", query, key, value must have the same shape.";
  }
  
  // 返回三个输出，形状与输入相同
  return {query_shape, key_shape, value_shape};
}

TypePtr CompressAttentionInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  
  auto query_type = input_args[0]->GetType();
  auto key_type = input_args[1]->GetType();
  auto value_type = input_args[2]->GetType();
  
  // 验证输入类型一致性
  if (query_type != key_type || key_type != value_type) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", query, key, value must have the same type.";
  }
  
  // 返回三个输出，类型与输入相同
  return std::make_shared<Tuple>(std::vector<TypePtr>{query_type, key_type, value_type});
}

}  // namespace ops
}  // namespace mindspore
