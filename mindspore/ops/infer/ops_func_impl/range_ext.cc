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

#include "infer/ops_func_impl/range_ext.h"
#include <memory>
#include <utility>

#include "ops/ops_frontend_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/log_adapter.h"
#include "abstract/abstract_value.h"
#include "ops_utils/op_constants.h"

namespace mindspore {
namespace ops {
namespace {
template <typename T>
std::optional<T> GetValueUnknownHere(const InferInfoPtrList &input_args, const size_t index) {
  return input_args[index]->GetScalarValue<T>();
}

std::pair<int64_t, double> GetValueUnknown(const InferInfoPtrList &input_args, const size_t index) {
  double value = 1;
  int64_t size = 1;
  auto value_type = input_args[index]->GetType();
  if (value_type == kNumberTypeFloat64 || value_type == kNumberTypeDouble) {
    auto value_opt = GetValueUnknownHere<double>(input_args, index);
    if (MS_UNLIKELY(!value_opt.has_value())) {
      size = abstract::Shape::kShapeDimAny;
      return std::make_pair(size, value);
    }
    value = value_opt.value();
  } else if (value_type == kNumberTypeInt64) {
    auto value_opt = GetValueUnknownHere<int64_t>(input_args, index);
    if (MS_UNLIKELY(!value_opt.has_value())) {
      size = abstract::Shape::kShapeDimAny;
      return std::make_pair(size, value);
    }
    value = static_cast<double>(value_opt.value());
  } else if (value_type == kNumberTypeBool) {
    auto value_opt = GetValueUnknownHere<bool>(input_args, index);
    if (MS_UNLIKELY(!value_opt.has_value())) {
      size = abstract::Shape::kShapeDimAny;
      return std::make_pair(size, value);
    }
    value = static_cast<double>(value_opt.value());
  } else if (value_type == kNumberTypeInt32 || value_type == kNumberTypeInt) {
    auto value_opt = GetValueUnknownHere<int32_t>(input_args, index);
    if (MS_UNLIKELY(!value_opt.has_value())) {
      size = abstract::Shape::kShapeDimAny;
      return std::make_pair(size, value);
    }
    value = static_cast<double>(value_opt.value());
  } else if (value_type == kNumberTypeFloat32 || value_type == kNumberTypeFloat) {
    auto value_opt = GetValueUnknownHere<float>(input_args, index);
    if (MS_UNLIKELY(!value_opt.has_value())) {
      size = abstract::Shape::kShapeDimAny;
      return std::make_pair(size, value);
    }
    value = static_cast<double>(value_opt.value());
  }
  return std::make_pair(size, value);
}

int64_t ComputeShapeSize(const InferInfoPtrList &input_args) {
  std::pair<int64_t, double> start_pair = GetValueUnknown(input_args, kInputIndex0);
  std::pair<int64_t, double> end_pair = GetValueUnknown(input_args, kInputIndex1);
  std::pair<int64_t, double> step_pair = GetValueUnknown(input_args, kInputIndex2);
  double start_value = start_pair.second;
  double end_value = end_pair.second;
  double step_value = step_pair.second;

  if (start_pair.first == abstract::Shape::kShapeDimAny || end_pair.first == abstract::Shape::kShapeDimAny ||
      step_pair.first == abstract::Shape::kShapeDimAny) {
    return abstract::Shape::kShapeDimAny;
  }
  double shape_size = std::floor((end_value - start_value) / step_value);
  int64_t shape_size_int = static_cast<int64_t>(shape_size) + 1;

  return static_cast<int64_t>(shape_size_int);
}

double ComputeShapeSizeInferValue(const std::vector<AbstractBasePtr> &input_args, const size_t index) {
  double value = 1;
  auto value_type = input_args[index]->GetType()->type_id();
  if (value_type == kNumberTypeFloat64 || value_type == kNumberTypeDouble) {
    auto value_opt = GetScalarValue<double>(input_args[index]->GetValue());
    if (MS_UNLIKELY(!value_opt.has_value())) {
      MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
    }
    value = value_opt.value();
  } else if (value_type == kNumberTypeInt64) {
    auto value_opt = GetScalarValue<int64_t>(input_args[index]->GetValue());
    if (MS_UNLIKELY(!value_opt.has_value())) {
      MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
    }
    value = static_cast<double>(value_opt.value());
  } else if (value_type == kNumberTypeBool) {
    auto value_opt = GetScalarValue<bool>(input_args[index]->GetValue());
    if (MS_UNLIKELY(!value_opt.has_value())) {
      MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
    }
    value = static_cast<double>(value_opt.value());
  } else if (value_type == kNumberTypeInt32 || value_type == kNumberTypeInt) {
    auto value_opt = GetScalarValue<int32_t>(input_args[index]->GetValue());
    if (MS_UNLIKELY(!value_opt.has_value())) {
      MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
    }
    value = static_cast<double>(value_opt.value());
  } else if (value_type == kNumberTypeFloat32 || value_type == kNumberTypeFloat) {
    auto value_opt = GetScalarValue<float>(input_args[index]->GetValue());
    if (MS_UNLIKELY(!value_opt.has_value())) {
      MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
    }
    value = static_cast<double>(value_opt.value());
  }
  return value;
}

template <typename T>
ValuePtr RangeExtImpl(const TypeId dtype, const double start, const double end, const double step,
                      const std::vector<int64_t> &out_shape) {
  ValuePtr res = nullptr;
  // make tensor
  auto tensor = std::make_shared<tensor::Tensor>(dtype, out_shape);

  // assign value
  auto output = static_cast<T *>(tensor->data_c());
  MS_EXCEPTION_IF_NULL(output);
  for (int64_t index = 0; index < out_shape[0]; index++) {
    output[index] = static_cast<T>(step * index + start);
  }
  res = tensor;

  return res;
}
}  // namespace

ShapeArray RangeExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_args) const {
  auto shape_size = ComputeShapeSize(input_args);
  ShapeVector out_shape;
  if (shape_size < 0) {
    out_shape.push_back(abstract::Shape::kShapeDimAny);
    return {out_shape};
  }
  out_shape.push_back(shape_size);
  return {out_shape};
}

std::vector<TypeId> RangeExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                const InferInfoPtrList &input_args) const {
  if (input_args[kInputIndex3]->IsNone()) {
    return {kNumberTypeFloat32};
  }
  auto dtype_id = input_args[kInputIndex3]->GetScalarValue<int64_t>();
  if (!dtype_id.has_value()) {
    return {kNumberTypeFloat32};
  }
  auto dtype_type = static_cast<TypeId>(dtype_id.value());
  return {dtype_type};
}

class RangeExtFrontendFuncImpl final : public OpFrontendFuncImpl {
 public:
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    auto dtype_id = kNumberTypeFloat32;
    auto value_ptr = input_args[kInputIndex3]->GetValue();
    MS_EXCEPTION_IF_NULL(value_ptr);
    if ((value_ptr->isa<None>()) || (value_ptr->ContainsValueAny())) {
      dtype_id = kNumberTypeFloat32;
    } else {
      auto dtype_type = GetScalarValue<int64_t>(input_args[kInputIndex3]->GetValue());
      if (!dtype_type.has_value()) {
        dtype_id = kNumberTypeFloat32;
      } else {
        dtype_id = static_cast<TypeId>(dtype_type.value());
      }
    }
    auto dtype_type = GetScalarValue<int64_t>(input_args[kInputIndex3]->GetValue());
    if (!dtype_type.has_value()) {
      dtype_id = kNumberTypeFloat32;
    }
    double start_value = ComputeShapeSizeInferValue(input_args, kInputIndex0);
    double end_value = ComputeShapeSizeInferValue(input_args, kInputIndex1);
    double step_value = ComputeShapeSizeInferValue(input_args, kInputIndex2);

    double shape_size = std::floor((end_value - start_value) / step_value);
    int64_t shape_size_int = static_cast<int64_t>(static_cast<int64_t>(shape_size) + 1);
    std::vector<int64_t> out_shape = {shape_size_int};

    ValuePtr res_tensor = nullptr;
    if (dtype_id == kNumberTypeFloat64 || dtype_id == kNumberTypeDouble) {
      res_tensor = RangeExtImpl<double>(dtype_id, start_value, end_value, step_value, out_shape);
    } else if (dtype_id == kNumberTypeInt64) {
      res_tensor = RangeExtImpl<int64_t>(dtype_id, start_value, end_value, step_value, out_shape);
    } else if (dtype_id == kNumberTypeInt32 || dtype_id == kNumberTypeInt) {
      res_tensor = RangeExtImpl<int32_t>(dtype_id, start_value, end_value, step_value, out_shape);
    } else if (dtype_id == kNumberTypeFloat32 || dtype_id == kNumberTypeFloat) {
      res_tensor = RangeExtImpl<float>(dtype_id, start_value, end_value, step_value, out_shape);
    } else if (dtype_id == kNumberTypeBFloat16) {
      res_tensor = RangeExtImpl<bfloat16>(dtype_id, start_value, end_value, step_value, out_shape);
    } else {
      MS_LOG(DEBUG) << "For Range, the dtype of input must be int32, int64, float32, float64, bfloat16, but got "
                    << TypeIdToString(dtype_id) << ".";
      return nullptr;
    }

    return res_tensor;
  }
};

REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("RangeExt", RangeExtFrontendFuncImpl);
}  // namespace ops
}  // namespace mindspore
