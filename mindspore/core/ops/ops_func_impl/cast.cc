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

#include "ops/ops_func_impl/cast.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr CastFuncImpl::InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto x = input_args[0];
  abstract::BaseShapePtr shape_ptr{nullptr};
  if (CheckAndConvertUtils::IsTensor(input_args[kInputIndex0])) {
    auto shape = x->GetShape();
    MS_EXCEPTION_IF_NULL(shape);
    shape_ptr = shape->cast<abstract::ShapePtr>();
  } else if (CheckAndConvertUtils::IsScalar(input_args[kInputIndex0])) {
    shape_ptr = std::make_shared<abstract::Shape>(ShapeVector{});
  } else {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', input should be a Tensor or a number.";
  }
  MS_EXCEPTION_IF_NULL(shape_ptr);
  return shape_ptr;
}

TypePtr CastFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_type = input_args[0]->GetType();

  constexpr int64_t kCastInputNumWithDtype = 2;
  if (input_args.size() != kCastInputNumWithDtype) {
    MS_LOG(EXCEPTION) << "Cast input num is not 2";
  }
  auto dst_type = input_args[1]->GetValue();
  MS_EXCEPTION_IF_NULL(dst_type);
  auto dst_type_imm =  GetValue<int64_t>(dst_type);
  return std::make_shared<TensorType>(TypeIdToType(static_cast<TypeId>(dst_type_imm)));
}
}  // namespace ops
}  // namespace mindspore
