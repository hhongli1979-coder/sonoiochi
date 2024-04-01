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

#include <memory>
#include <string>
#include "ops/ops_func_impl/dropout.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
const int64_t kDropoutGenMaskMaskConvertLen = 128;
int64_t CalOutputShape(const PrimitivePtr &primitive, const ShapeVector &value_shape_vec) {
  int64_t count = 1;
  for (size_t i = 0; i < value_shape_vec.size(); i++) {
    auto dim_value = value_shape_vec[i];
    if (dim_value <= 0) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name()
                        << "', each dim of 'shape' must be greater than 0, but got shape[" << i << "]: " << dim_value
                        << ".";
    }

    if (std::numeric_limits<int64_t>::max() / count / dim_value < 1) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', integer multiply integer overflow.";
    }
    count *= value_shape_vec[i];
  }

  int64_t n128s = count / kDropoutGenMaskMaskConvertLen;
  if ((count % kDropoutGenMaskMaskConvertLen) != 0) {
    n128s++;
  }
  int64_t bytes_count = n128s * 16;

  return bytes_count;
}

BaseShapePtr DropoutAscendFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape_ptr = input_args[kInputIndex0]->GetShape();
  auto x_shape = x_shape_ptr->GetShapeVector();
  ShapeVector mask_shape;
  mask_shape.push_back(CalOutputShape(primitive, x_shape));
  auto mask_shape_ptr = std::make_shared<abstract::TensorShape>(mask_shape);
  MS_LOG(ERROR) << "1";
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{x_shape_ptr, mask_shape_ptr});
}

TypePtr DropoutAscendFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_type = input_args[0]->GetType();
  const std::set<TypePtr> valid_types = {kFloat16, kBFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type, kUInt8});
}

BaseShapePtr DropoutFuncImpl::InferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape_ptr = input_args[kInputIndex0]->GetShape();
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{x_shape_ptr, x_shape_ptr});
}

TypePtr DropoutFuncImpl::InferType(const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_type = input_args[0]->GetType();
  const std::set<TypePtr> valid_types = {kFloat16, kBFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type, x_type});
}
}  // namespace ops
}  // namespace mindspore
