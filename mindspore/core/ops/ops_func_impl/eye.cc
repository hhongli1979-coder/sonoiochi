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

#include "ops/ops_func_impl/eye.h"
#include <memory>
#include "ops/op_utils.h"
#include "ir/dtype.h"

namespace mindspore {
namespace ops {
BaseShapePtr EyeFuncImpl::InferShape(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  int64_t n = abstract::Shape::kShapeDimAny;
  int64_t m = abstract::Shape::kShapeDimAny;
  auto n_ptr = GetScalarValue<int64_t>(input_args[0]->BuildValue());
  auto m_ptr = GetScalarValue<int64_t>(input_args[1]->BuildValue());

  if (n_ptr.has_value()) {
    n = n_ptr.value();
    MS_CHECK_VALUE(n >= 0, primitive->name() + " error: n value can not be negative.");
  }
  if (m_ptr.has_value()) {
    m = m_ptr.value();
    MS_CHECK_VALUE(m >= 0, primitive->name() + " error: n value can not be negative.");
  }

  return std::make_shared<abstract::TensorShape>(ShapeVector{n, m});
}

TypePtr EyeFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto dtype_ptr = GetScalarValue<int64_t>(input_args[kInputIndex2]->BuildValue());
  if (dtype_ptr.has_value()) {
    return TypeIdToType(static_cast<TypeId>(dtype_ptr.value()))->Clone();
  }
  return nullptr;
}

/*

template <typename T>
void ImpleEye(int64_t num_n_, int64_t num_m_, void *target) {
  MS_EXCEPTION_IF_NULL(target);
  int64_t num_min = (num_n_ > num_m_) ? num_m_ : num_n_;
  auto result_data = static_cast<T *>(target);
  T num = static_cast<T>(1);
  for (int64_t i = 0; i < num_min; i++) {
    result_data[(num_m_ + 1) * i] = static_cast<T>(num);
  }
}

ValuePtr EyeInferValue(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  if (input_args.empty()) {
    return nullptr;
  }
  auto n_pt = input_args[0]->BuildValue();
  auto m_pt = input_args[1]->BuildValue();
  auto dtype_value_ = input_args[2]->BuildValue();
  if (n_pt == nullptr || m_pt == nullptr || dtype_value_ == nullptr) {
    return nullptr;
  }
  EyeCheck(input_args);
  auto num_n_ = GetValue<int64_t>(n_pt);
  auto num_m_ = GetValue<int64_t>(m_pt);
  CheckAndConvertUtils::Check("n", num_n_, kGreaterEqual, 0, prim_name);
  CheckAndConvertUtils::Check("m", num_m_, kGreaterEqual, 0, prim_name);
  auto type_id = dtype_value_->cast<TypePtr>()->type_id();
  auto shape = EyeInferShape(prim, input_args);
  auto result_tensor = std::make_shared<tensor::Tensor>(type_id, shape->shape());
  auto result_datac = result_tensor->data_c();
  switch (type_id) {
    case kNumberTypeInt8: {
      ImpleEye<int8_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeInt16: {
      ImpleEye<int16_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeInt32: {
      ImpleEye<int32_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeInt64: {
      ImpleEye<int64_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeUInt8: {
      ImpleEye<uint8_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeUInt16: {
      ImpleEye<uint16_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeUInt32: {
      ImpleEye<uint32_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeUInt64: {
      ImpleEye<uint64_t>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeFloat16: {
      ImpleEye<float16>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeFloat32: {
      ImpleEye<float>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeFloat64: {
      ImpleEye<double>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeComplex64: {
      ImpleEye<std::complex<float>>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeComplex128: {
      ImpleEye<std::complex<double>>(num_n_, num_m_, result_datac);
      break;
    }
    case kNumberTypeBool: {
      ImpleEye<bool>(num_n_, num_m_, result_datac);
      break;
    }
    default: {
      MS_EXCEPTION(TypeError) << "Eye unsupported current data type . ";
    }
  }
  return result_tensor;
}
*/
}  // namespace ops
}  // namespace mindspore
