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

#include <memory>
#include <set>
#include <string>
#include "ops/ops_func_impl/normal_float_float.h"
#include "ops/op_utils.h"
#include "ir/dtype.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
BaseShapePtr NormalFloatFloatFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  // Get input tensor shape.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  if (!CheckAndConvertUtils::IsTensor(input_args[kInputIndex0]) &&
      !CheckAndConvertUtils::IsTensor(input_args[kInputIndex1])) {
    auto shape_array_opt = GetArrayValue<int64_t>(input_args[kInputIndex2]);
    auto shape_array = shape_array_opt.value();
    if (!shape_array.HasUnknownValue()) {
      std::vector<int64_t> shape_vec = shape_array.ToVector();
      auto x_shape_ptr = std::make_shared<abstract::Shape>(shape_vec);
      return x_shape_ptr;
    } else {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', shape is invalid: " << input_args[kInputIndex2]->ToString() << ".";
    }
  } else {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', mean and std must be float, but got: " << input_args[kInputIndex0]->ToString()
                            << " and, " << input_args[kInputIndex1]->ToString() << ".";
  }
}

TypePtr NormalFloatFloatFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  return std::make_shared<TensorType>(kFloat32);
}
}  // namespace ops
}  // namespace mindspore
