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

#include "ops/ops_func_impl/sequence_to_tensor.h"
#include <memory>
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"

namespace mindspore::ops {
BaseShapePtr SequenceToTensorFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto base_shape = input_args[kInputIndex0]->GetShape();
  if (MS_UNLIKELY(base_shape->isa<abstract::DynamicSequenceShape>())) {
    return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::TensorShape::kShapeDimAny});
  }

  auto sequence = base_shape->cast<abstract::SequenceShapePtr>();
  if (MS_UNLIKELY(sequence == nullptr)) {
    MS_EXCEPTION(TypeError) << "For Primitive[" << primitive->name() << "], first input must be a sequence, but got "
                            << base_shape->ToString();
  }
  return std::make_shared<abstract::TensorShape>(ShapeVector{SizeToLong(sequence->size())});
}

TypePtr SequenceToTensorFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  auto dtype_ptr = GetScalarValue<int64_t>(input_args[kInputIndex1]->GetValue());
  MS_CHECK_VALUE(dtype_ptr.has_value(), primitive->name() + " error: dtype input should has valid value.");
  return std::make_shared<TensorType>(TypeIdToType(static_cast<TypeId>(dtype_ptr.value())));
}
}  // namespace mindspore::ops
