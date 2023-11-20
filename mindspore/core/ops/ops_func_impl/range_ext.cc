// /**
//  * Copyright 2023 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */

// #include <memory>
// #include <vector>
// #include "abstract/dshape.h"
// #include "ops/op_utils.h"
// #include "utils/log_adapter.h"
// #include "ops/ops_func_impl/range_ext.h"

// namespace mindspore::ops {
// namespace {
// template <typename T>
// BaseShapePtr CalculateRangeShapeSize(const ValuePtr start_ptr, const ValuePtr limit_ptr, const ValuePtr delta_ptr) {
//   ShapeVector out_shape = {};
//   auto start_opt = GetScalarValue<T>(start_ptr);
//   auto limit_opt = GetScalarValue<T>(limit_ptr);
//   auto delta_opt = GetScalarValue<T>(delta_ptr);

//   if (MS_UNLIKELY(!start_opt.has_value()) || MS_UNLIKELY(!limit_opt.has_value()) ||
//       MS_UNLIKELY(!delta_opt.has_value())) {
//     (void)out_shape.emplace_back(abstract::Shape::kShapeDimAny);
//     return std::make_shared<abstract::Shape>(out_shape);
//   }

//   auto start = start_opt.value();
//   auto limit = limit_opt.value();
//   auto delta = delta_opt.value();

//   if (delta == T(0)) {
//     MS_EXCEPTION(ValueError) << "For RangeExt, delta cannot be equal to zero.";
//   }
//   if (delta > 0 && start > limit) {
//     MS_EXCEPTION(ValueError) << "For RangeExt, delta cannot be positive when limit < start.";
//   }
//   if (delta < 0 && start < limit) {
//     MS_EXCEPTION(ValueError) << "For RangeExt, delta cannot be negative when limit > start.";
//   }

//   int64_t shape_size = 0;
//   if (std::is_integral<T>::value) {
//     shape_size = static_cast<int64_t>((std::abs(limit - start) + std::abs(delta) - 1) / std::abs(delta));
//   } else {
//     shape_size = static_cast<int64_t>(std::ceil(std::abs((limit - start) / delta)));
//   }

//   if (shape_size < 0) {
//     MS_EXCEPTION(ValueError) << "For RangeExt, infer shape error, shape_size [" << shape_size << "] is negative.";
//   }

//   (void)out_shape.emplace_back(shape_size);
//   return std::make_shared<abstract::TensorShape>(out_shape);
// }
// }  // namespace

// BaseShapePtr RangeExtFuncImpl::InferShape(const PrimitivePtr &primitive,
//                                           const std::vector<AbstractBasePtr> &input_args) const {
//   auto start_value = input_args[kInputIndex0]->GetValue();
//   auto end_value = input_args[kInputIndex1]->GetValue();
//   auto step_value = input_args[kInputIndex2]->GetValue();
//   MS_EXCEPTION_IF_NULL(start_value);
//   MS_EXCEPTION_IF_NULL(end_value);
//   MS_EXCEPTION_IF_NULL(step_value);
//   return CalculateRangeShapeSize<float>(start_value, end_value, step_value);
// }

// TypePtr RangeExtFuncImpl::InferType(const PrimitivePtr &primitive,
//                                     const std::vector<AbstractBasePtr> &input_args) const {
//   auto start_type = input_args[kInputIndex0]->GetType();
//   MS_EXCEPTION_IF_NULL(start_type);
//   MS_LOG(ERROR) << "==========infer type " << start_type->Clone()->ToString();
//   return start_type->Clone();
// }
// }  // namespace mindspore::ops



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
 * endations under the License.
 */

#include <memory>
#include <vector>
#include "abstract/dshape.h"
#include "ops/op_utils.h"
#include "utils/log_adapter.h"
#include "ops/ops_func_impl/range_ext.h"

namespace mindspore::ops {
namespace {
template <typename T>

// float GetAndConvert(ValuePtr point, ) {

// }

BaseShapePtr CalculateRangeShapeSize(const ValuePtr start_ptr, const ValuePtr end_ptr, const ValuePtr step_ptr) {
  ShapeVector out_shape = {};
    MS_LOG(ERROR) << "==========start_ptr->type_name(): " << start_ptr->type_name();//Int64Imm
    MS_LOG(ERROR) << "==========end_ptr->type_name(): " << end_ptr->type_name();//Int64Imm
    MS_LOG(ERROR) << "==========step_ptr->type_name(): " << step_ptr->type_name();//Fp32Imm
  // auto start_type_name = start_ptr->type_name();
  // auto start_type_name = start_ptr->type_name();
  // auto start_type_name = start_ptr->type_name();
  bool has_value = true;
  float start;
  float end;
  float step;

  if (start_ptr->isa<FP32Imm>()) {
    auto start_opt = GetScalarValue<float>(start_ptr);
    has_value = has_value && start_opt.has_value();
    start = start_opt.value();
  } else {
    auto start_opt = GetScalarValue<int64_t>(start_ptr);
    has_value = has_value && start_opt.has_value();
    start = static_cast<float>(start_opt.value());
  }

  if (end_ptr->isa<FP32Imm>()) {
    auto end_opt = GetScalarValue<float>(end_ptr);
    has_value = has_value && end_opt.has_value();
    end = end_opt.value();
  } else {
    auto end_opt = GetScalarValue<int64_t>(end_ptr);
    has_value = has_value && end_opt.has_value();
    end = static_cast<float>(end_opt.value());
  }

  if (step_ptr->isa<FP32Imm>()) {
    auto step_opt = GetScalarValue<float>(step_ptr);
    has_value = has_value && step_opt.has_value();
    step = step_opt.value();
  } else {
    auto step_opt = GetScalarValue<int64_t>(step_ptr);
    has_value = has_value && step_opt.has_value();
    step = static_cast<float>(step_opt.value());
  }

  MS_LOG(ERROR) << "==========start: " << start;
  MS_LOG(ERROR) << "==========end: " << end;
  MS_LOG(ERROR) << "==========step: " << step;
  MS_LOG(ERROR) << "==========has_value: " << has_value;

  if (MS_UNLIKELY(!has_value)) {
    MS_LOG(ERROR) << "==========";
    (void)out_shape.emplace_back(abstract::Shape::kShapeDimAny);
    MS_LOG(ERROR) << "==========";
    return std::make_shared<abstract::Shape>(out_shape);
  }


  if (step == T(0)) {
    MS_LOG(ERROR) << "==========";
    MS_EXCEPTION(ValueError) << "For RangeExt, step cannot be equal to zero.";
  }
  if (step > 0 && start > end) {
    MS_EXCEPTION(ValueError) << "For RangeExt, step cannot be positive when end < start.";
  }
  if (step < 0 && start < end) {
    MS_EXCEPTION(ValueError) << "For RangeExt, step cannot be negative when end > start.";
  }

  int64_t shape_size = 0;
  if (std::is_integral<T>::value) {
    MS_LOG(ERROR) << "==========";
    shape_size = static_cast<int64_t>((std::abs(end - start) + std::abs(step) - 1) / std::abs(step));
    MS_LOG(ERROR) << "==========";
  } else {
    MS_LOG(ERROR) << "==========";
    shape_size = static_cast<int64_t>(std::ceil(std::abs((end - start) / step)));
    MS_LOG(ERROR) << "==========";
  }

  MS_LOG(ERROR) << "==========shape_size" << shape_size;
  if (shape_size < 0) {
    MS_EXCEPTION(ValueError) << "For RangeExt, infer shape error, shape_size [" << shape_size << "] is negative.";
  }

  (void)out_shape.emplace_back(shape_size);
  return std::make_shared<abstract::TensorShape>(out_shape);
}
}  // namespace

BaseShapePtr RangeExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) const {
  auto start_value = input_args[kInputIndex0]->GetValue();
  auto end_value = input_args[kInputIndex1]->GetValue();
  auto step_value = input_args[kInputIndex2]->GetValue();
  MS_EXCEPTION_IF_NULL(start_value);
  MS_EXCEPTION_IF_NULL(end_value);
  MS_EXCEPTION_IF_NULL(step_value);
  return CalculateRangeShapeSize<float>(start_value, end_value, step_value);
}

TypePtr RangeExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const {
  auto start_type = input_args[kInputIndex0]->GetType();
  auto end_type = input_args[kInputIndex1]->GetType();
  auto step_type = input_args[kInputIndex2]->GetType();

  auto start_type_id = start_type->type_id();
  auto end_type_id = end_type->type_id();
  auto step_type_id = step_type->type_id();
  MS_LOG(ERROR) << "==========start_type_id: " << start_type_id;
  MS_LOG(ERROR) << "==========end_type_id: " << end_type_id;
  MS_LOG(ERROR) << "==========step_type_id: " << step_type_id;

  if (start_type_id == kNumberTypeFloat32 || end_type_id == kNumberTypeFloat32 || step_type_id == kNumberTypeFloat32) {
    MS_LOG(ERROR) << "==========float type ";
    MS_LOG(ERROR) << "==========infer type " << kFloat64->ToString();
    return kFloat32;
  }

  MS_LOG(ERROR) << "==========infer type " << start_type->Clone()->type_name();
  return start_type->Clone();
}
}  // namespace mindspore::ops
