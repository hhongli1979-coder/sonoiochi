/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "ops/range.h"
#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void Range::set_d_type(const int64_t d_type) { (void)this->AddAttr(kDType, MakeValue(d_type)); }

int64_t Range::get_d_type() const {
  auto value_ptr = GetAttr(kDType);
  return GetValue<int64_t>(value_ptr);
}

void Range::set_start(const int64_t start) { (void)this->AddAttr(kStart, MakeValue(start)); }

int64_t Range::get_start() const { return GetValue<int64_t>(GetAttr(kStart)); }

void Range::set_limit(const int64_t limit) { (void)this->AddAttr(kLimit, MakeValue(limit)); }

int64_t Range::get_limit() const {
  auto value_ptr = GetAttr(kLimit);
  return GetValue<int64_t>(value_ptr);
}

void Range::set_delta(const int64_t delta) { (void)this->AddAttr(kDelta, MakeValue(delta)); }

int64_t Range::get_delta() const {
  auto value_ptr = GetAttr(kDelta);
  return GetValue<int64_t>(value_ptr);
}

void Range::Init(const int64_t d_type, const int64_t start, const int64_t limit, const int64_t delta) {
  this->set_d_type(d_type);
  this->set_start(start);
  this->set_limit(limit);
  this->set_delta(delta);
}

namespace {
#define IsSameType(source_type, cmp_type) (cmp_type->equal(source_type))
#define IsAnyValue(value_ptr) (value_ptr->isa<AnyValue>())
constexpr auto op_name = "Range";

template <typename T>
int64_t CalculateShape(tensor::TensorPtr start_ptr, tensor::TensorPtr limit_ptr, tensor::TensorPtr delta_ptr) {
  T start = *(reinterpret_cast<T *>(start_ptr->data_c()));
  T limit = *(reinterpret_cast<T *>(limit_ptr->data_c()));
  T delta = *(reinterpret_cast<T *>(delta_ptr->data_c()));
  bool valid_value = (delta == T(0) || (delta > 0 && start > limit) || (delta < 0 && start < limit));
  MS_EXCEPTION_IF_CHECK_FAIL(!valid_value, "input valid value.");
  int64_t shape_size = 0;
  if (std::is_integral<T>::value) {
    shape_size = static_cast<int64_t>((std::abs(limit - start) + std::abs(delta) - 1) / std::abs(delta));
  } else {
    shape_size = static_cast<int64_t>(std::ceil(std::abs((limit - start) / delta)));
  }
  return shape_size;
}

void check_dtype(TypePtr start_type, TypePtr limit_type, TypePtr delta_type) {
  std::set<TypePtr> support_types = {kInt32, kInt64, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTypeValid("start", start_type, support_types, op_name);
  (void)CheckAndConvertUtils::CheckTypeValid("limit", limit_type, support_types, op_name);
  (void)CheckAndConvertUtils::CheckTypeValid("delta", delta_type, support_types, op_name);
  bool same_type = IsSameType(start_type, limit_type) && IsSameType(limit_type, delta_type);
  if (!same_type) {
    MS_EXCEPTION(TypeError) << op_name << " has different input dataType.";
  }
}

void check_shape(const ShapeVector &start_shape, const ShapeVector &limit_shape, const ShapeVector &delta_shape) {
  CheckAndConvertUtils::Check("start shape", SizeToLong(start_shape.size()), kEqual, "", 0, op_name);
  CheckAndConvertUtils::Check("limie shape", SizeToLong(limit_shape.size()), kEqual, "", 0, op_name);
  CheckAndConvertUtils::Check("delta shape", SizeToLong(delta_shape.size()), kEqual, "", 0, op_name);
}

abstract::ShapePtr CheckAndInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  int64_t shape_size = abstract::Shape::SHP_ANY;
  MS_EXCEPTION_IF_NULL(primitive->GetAttr("maxlen"));
  int64_t max_len = GetValue<int64_t>(primitive->GetAttr("maxlen"));
  // inputs shape check
  auto start_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto limit_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto delta_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  check_shape(start_shape, limit_shape, delta_shape);

  auto start_value = input_args[kInputIndex0]->BuildValue();
  auto limit_value = input_args[kInputIndex1]->BuildValue();
  auto delta_value = input_args[kInputIndex2]->BuildValue();
  MS_EXCEPTION_IF_NULL(start_value);
  MS_EXCEPTION_IF_NULL(limit_value);
  MS_EXCEPTION_IF_NULL(delta_value);

  bool is_compile = (IsAnyValue(start_value) && IsAnyValue(limit_value) && IsAnyValue(delta_value));
  // not in compile, need inferShape
  if (!is_compile) {
    auto dtype = CheckAndConvertUtils::GetTensorInputType(kNameRange, input_args, kInputIndex0);
    auto start_tensor = start_value->cast<tensor::TensorPtr>();
    auto limit_tensor = limit_value->cast<tensor::TensorPtr>();
    auto delta_tensor = delta_value->cast<tensor::TensorPtr>();
    if (IsSameType(dtype, kInt) || IsSameType(dtype, kInt32)) {
      shape_size = CalculateShape<int32_t>(start_tensor, limit_tensor, delta_tensor);
    } else if (IsSameType(dtype, kInt64)) {
      shape_size = CalculateShape<int64_t>(start_tensor, limit_tensor, delta_tensor);
    } else if (IsSameType(dtype, kFloat) || IsSameType(dtype, kFloat32)) {
      shape_size = CalculateShape<float>(start_tensor, limit_tensor, delta_tensor);
    } else if (IsSameType(dtype, kFloat64)) {
      shape_size = CalculateShape<double>(start_tensor, limit_tensor, delta_tensor);
    } else {
      MS_EXCEPTION(TypeError) << "Range has unsupported dataType: " << dtype;
    }
    if (shape_size < 0) {
      MS_EXCEPTION(ValueError) << "Range infer shape error, shape_size [" << shape_size << "] is negative";
    }
  }

  if (shape_size > max_len) {
    MS_EXCEPTION(ValueError) << "Range output size " << shape_size << " should no more than max_len = " << max_len;
  }

  ShapeVector out_shape = {};
  if (is_compile) {
    out_shape.emplace_back(abstract::Shape::SHP_ANY);
    ShapeVector out_min_shape = {0};
    ShapeVector out_max_shape = {max_len};
    return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);
  }

  out_shape.emplace_back(shape_size);
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr CheckAndInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto start_type = CheckAndConvertUtils::GetTensorInputType(kNameRange, input_args, kInputIndex0);
  auto limit_type = CheckAndConvertUtils::GetTensorInputType(kNameRange, input_args, kInputIndex1);
  auto delta_type = CheckAndConvertUtils::GetTensorInputType(kNameRange, input_args, kInputIndex2);
  MS_EXCEPTION_IF_NULL(start_type);
  MS_EXCEPTION_IF_NULL(limit_type);
  MS_EXCEPTION_IF_NULL(delta_type);
  check_dtype(start_type, limit_type, delta_type);
  return start_type;
}

AbstractBasePtr RangeInferWithInTensors(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, op_name);
  // infer type must in before
  auto infer_type = CheckAndInferType(primitive, input_args);
  auto infer_shape = CheckAndInferShape(primitive, input_args);
  // log information
  MS_LOG(INFO) << "[Range][RangeInferWithInTensors] shape " << infer_shape->ToString();
  MS_LOG(INFO) << "[Range][RangeInferWithInTensors] type " << infer_type;
  return abstract::MakeAbstract(infer_shape, infer_type);
}
}  // namespace

AbstractBasePtr RangeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  int64_t shape_size = 0;
  const size_t max_input_num = 3;
  const size_t input_num_one = 1;
  if (input_args.size() == max_input_num) {
    // for Ascend or CPU
    return RangeInferWithInTensors(primitive, input_args);
  } else if (input_args.size() == input_num_one) {
    return input_args[0]->Broaden();
  } else {
    int64_t start = GetValue<int64_t>(primitive->GetAttr(kStart));
    int64_t limit = GetValue<int64_t>(primitive->GetAttr(kLimit));
    int64_t delta = GetValue<int64_t>(primitive->GetAttr(kDelta));
    shape_size =
      std::max(static_cast<int64_t>(std::ceil(LongToDouble(limit - start) / delta)), static_cast<int64_t>(0));
  }
  return std::make_shared<abstract::AbstractTensor>(
    kInt32, std::make_shared<abstract::Shape>(std::vector<int64_t>{shape_size}));
}
REGISTER_PRIMITIVE_EVAL_IMPL(Range, prim::kPrimRange, RangeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
