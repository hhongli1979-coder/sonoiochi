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

#include "ops/ops_frontend_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/log_adapter.h"
#include "abstract/abstract_value.h"
#include "ops_utils/op_constants.h"

namespace mindspore {
namespace ops {
namespace {
bool CheckDtypeValidAndIsInteger(const InferInfoPtrList &input_args) {
  if (input_args[kInputIndex3]->IsNone()) {
    return false;
  }
  auto dtype_opt = input_args[kInputIndex3]->GetScalarValue<int64_t>();
  if (!dtype_opt.has_value()) {
    return false;
  }
  auto dtype_id = static_cast<TypeId>(dtype_opt.value());
  if (dtype_id == kNumberTypeFloat16 || dtype_id == kNumberTypeFloat32 || dtype_id == kNumberTypeFloat64 ||
      dtype_id == kNumberTypeBFloat16) {
    return false;
  }
  if (dtype_id == kNumberTypeInt32 || dtype_id == kNumberTypeInt64) {
    return true;
  }
  MS_EXCEPTION(ValueError) << "For Arange, the dtype argument must be: "
                           << "int32, int64, float16, float32, float64, or bfloat16, but got "
                           << TypeIdToString(dtype_id) << ".";
}

template <typename T>
std::optional<T> GetValueUnknownHere(const InferInfoPtrList &input_args, const size_t index) {
  return input_args[index]->GetScalarValue<T>();
}

int64_t ComputeShapeSize(const InferInfoPtrList &input_args, bool result_type_is_int) {
  float start_value = 1;
  auto start_type = input_args[kInputIndex0]->GetType();
  if (start_type == kNumberTypeFloat64 || start_type == kNumberTypeDouble) {
    auto start_opt = GetValueUnknownHere<double>(input_args, kInputIndex0);
    if (MS_UNLIKELY(!start_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    start_value = start_opt.value();
  } else if (start_type == kNumberTypeInt64) {
    auto start_opt = GetValueUnknownHere<int64_t>(input_args, kInputIndex0);
    if (MS_UNLIKELY(!start_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    start_value = static_cast<double>(start_opt.value());
  } else if (start_type == kNumberTypeBool) {
    auto start_opt = GetValueUnknownHere<bool>(input_args, kInputIndex0);
    if (MS_UNLIKELY(!start_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    start_value = static_cast<double>(start_opt.value());
  } else if (start_type == kNumberTypeInt32 || start_type == kNumberTypeInt) {
    auto start_opt = GetValueUnknownHere<int32_t>(input_args, kInputIndex0);
    if (MS_UNLIKELY(!start_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    start_value = static_cast<double>(start_opt.value());
  } else if (start_type == kNumberTypeFloat32 || start_type == kNumberTypeFloat) {
    auto start_opt = GetValueUnknownHere<float>(input_args, kInputIndex0);
    if (MS_UNLIKELY(!start_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    start_value = static_cast<double>(start_opt.value());
  }

  float end_value = 1;
  auto end_type = input_args[kInputIndex1]->GetType();
  if (end_type == kNumberTypeFloat64 || end_type == kNumberTypeDouble) {
    auto end_opt = GetValueUnknownHere<double>(input_args, kInputIndex1);
    if (MS_UNLIKELY(!end_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    end_value = end_opt.value();
  } else if (end_type == kNumberTypeInt64) {
    auto end_opt = GetValueUnknownHere<int64_t>(input_args, kInputIndex1);
    if (MS_UNLIKELY(!end_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    end_value = static_cast<double>(end_opt.value());
  } else if (end_type == kNumberTypeBool) {
    auto end_opt = GetValueUnknownHere<bool>(input_args, kInputIndex1);
    if (MS_UNLIKELY(!end_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    end_value = static_cast<double>(end_opt.value());
  } else if (end_type == kNumberTypeInt32 || end_type == kNumberTypeInt) {
    auto end_opt = GetValueUnknownHere<int32_t>(input_args, kInputIndex1);
    if (MS_UNLIKELY(!end_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    end_value = static_cast<double>(end_opt.value());
  } else if (end_type == kNumberTypeFloat32 || end_type == kNumberTypeFloat) {
    auto end_opt = GetValueUnknownHere<float>(input_args, kInputIndex1);
    if (MS_UNLIKELY(!end_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    end_value = static_cast<double>(end_opt.value());
  }

  float step_value = 1;
  auto step_type = input_args[kInputIndex2]->GetType();
  if (step_type == kNumberTypeFloat64 || step_type == kNumberTypeDouble) {
    auto step_opt = GetValueUnknownHere<double>(input_args, kInputIndex2);
    if (MS_UNLIKELY(!step_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    step_value = step_opt.value();
  } else if (step_type == kNumberTypeInt64) {
    auto step_opt = GetValueUnknownHere<int64_t>(input_args, kInputIndex2);
    if (MS_UNLIKELY(!step_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    step_value = static_cast<double>(step_opt.value());
  } else if (step_type == kNumberTypeBool) {
    auto step_opt = GetValueUnknownHere<bool>(input_args, kInputIndex2);
    if (MS_UNLIKELY(!step_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    step_value = static_cast<double>(step_opt.value());
  } else if (step_type == kNumberTypeInt32 || step_type == kNumberTypeInt) {
    auto step_opt = GetValueUnknownHere<int32_t>(input_args, kInputIndex2);
    if (MS_UNLIKELY(!step_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    step_value = static_cast<double>(step_opt.value());
  } else if (step_type == kNumberTypeFloat32 || step_type == kNumberTypeFloat) {
    auto step_opt = GetValueUnknownHere<float>(input_args, kInputIndex2);
    if (MS_UNLIKELY(!step_opt.has_value())) {
      return abstract::Shape::kShapeDimAny;
    }
    step_value = static_cast<double>(step_opt.value());
  }

  double shape_size = std::floor((end_value - start_value) / step_value);
  shape_size = static_cast<int64_t>(shape_size) + 1;

  return static_cast<int64_t>(shape_size);
}

template <typename T>
ValuePtr RangeExtImpl(const TypeId dtype, const double start, const double end, const double step,
                      std::vector<int64_t> &out_shape) {
  ValuePtr res = nullptr;
  // make tensor
  auto tensor = std::make_shared<tensor::Tensor>(dtype, out_shape);

  auto size = tensor->Size();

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
  auto result_type_is_int = CheckDtypeValidAndIsInteger(input_args);
  auto shape_size = ComputeShapeSize(input_args, result_type_is_int);
  ShapeVector out_shape;
  if (shape_size < 0) {
    ShapeVector out_shape = {abstract::Shape::kShapeDimAny};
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
    const auto &value_ptr = input_args[kInputIndex3]->GetValue();
    if (value_ptr == nullptr || value_ptr->isa<ValueAny>()) {
      dtype_id = kNumberTypeFloat32;
    }
    auto dtype_type = GetScalarValue<int64_t>(input_args[kInputIndex3]->GetValue());
    if (!dtype_type.has_value()) {
      dtype_id = kNumberTypeFloat32;
    }
    dtype_id = static_cast<TypeId>(dtype_type.value());

    auto start_type = input_args[kInputIndex0]->GetType()->type_id();
    double start_value = 1;
    if (start_type == kNumberTypeFloat64 || start_type == kNumberTypeDouble) {
      auto start_opt = GetScalarValue<double>(input_args[kInputIndex0]->GetValue());
      if (MS_UNLIKELY(!start_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      start_value = start_opt.value();
    } else if (start_type == kNumberTypeInt64) {
      auto start_opt = GetScalarValue<int64_t>(input_args[kInputIndex0]->GetValue());
      if (MS_UNLIKELY(!start_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      start_value = static_cast<double>(start_opt.value());
    } else if (start_type == kNumberTypeBool) {
      auto start_opt = GetScalarValue<bool>(input_args[kInputIndex0]->GetValue());
      if (MS_UNLIKELY(!start_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      start_value = static_cast<double>(start_opt.value());
    } else if (start_type == kNumberTypeInt32 || start_type == kNumberTypeInt) {
      auto start_opt = GetScalarValue<int32_t>(input_args[kInputIndex0]->GetValue());
      if (MS_UNLIKELY(!start_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      start_value = static_cast<double>(start_opt.value());
    } else if (start_type == kNumberTypeFloat32 || start_type == kNumberTypeFloat) {
      auto start_opt = GetScalarValue<float>(input_args[kInputIndex0]->GetValue());
      if (MS_UNLIKELY(!start_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      start_value = static_cast<double>(start_opt.value());
    }

    auto end_type = input_args[kInputIndex1]->GetType()->type_id();
    double end_value = 1;
    if (end_type == kNumberTypeFloat64 || end_type == kNumberTypeDouble) {
      auto end_opt = GetScalarValue<double>(input_args[kInputIndex1]->GetValue());
      if (MS_UNLIKELY(!end_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      end_value = end_opt.value();
    } else if (end_type == kNumberTypeInt64) {
      auto end_opt = GetScalarValue<int64_t>(input_args[kInputIndex1]->GetValue());
      if (MS_UNLIKELY(!end_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      end_value = static_cast<double>(end_opt.value());
    } else if (end_type == kNumberTypeBool) {
      auto end_opt = GetScalarValue<bool>(input_args[kInputIndex1]->GetValue());
      if (MS_UNLIKELY(!end_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      end_value = static_cast<double>(end_opt.value());
    } else if (end_type == kNumberTypeInt32 || end_type == kNumberTypeInt) {
      auto end_opt = GetScalarValue<int32_t>(input_args[kInputIndex1]->GetValue());
      if (MS_UNLIKELY(!end_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      end_value = static_cast<double>(end_opt.value());
    } else if (end_type == kNumberTypeFloat32 || end_type == kNumberTypeFloat) {
      auto end_opt = GetScalarValue<float>(input_args[kInputIndex1]->GetValue());
      if (MS_UNLIKELY(!end_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      end_value = static_cast<double>(end_opt.value());
    }

    auto step_type = input_args[kInputIndex2]->GetType()->type_id();
    double step_value = 1;
    if (step_type == kNumberTypeFloat64 || step_type == kNumberTypeDouble) {
      auto step_opt = GetScalarValue<double>(input_args[kInputIndex2]->GetValue());
      if (MS_UNLIKELY(!step_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      step_value = step_opt.value();
    } else if (step_type == kNumberTypeInt64) {
      auto step_opt = GetScalarValue<int64_t>(input_args[kInputIndex2]->GetValue());
      if (MS_UNLIKELY(!step_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      step_value = static_cast<double>(step_opt.value());
    } else if (step_type == kNumberTypeBool) {
      auto step_opt = GetScalarValue<bool>(input_args[kInputIndex2]->GetValue());
      if (MS_UNLIKELY(!step_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      step_value = static_cast<double>(step_opt.value());
    } else if (step_type == kNumberTypeInt32 || step_type == kNumberTypeInt) {
      auto step_opt = GetScalarValue<int32_t>(input_args[kInputIndex2]->GetValue());
      if (MS_UNLIKELY(!step_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      step_value = static_cast<double>(step_opt.value());
    } else if (step_type == kNumberTypeFloat32 || step_type == kNumberTypeFloat) {
      auto step_opt = GetScalarValue<float>(input_args[kInputIndex2]->GetValue());
      if (MS_UNLIKELY(!step_opt.has_value())) {
        MS_EXCEPTION(ValueError) << "For Range, the start value is invalid. Please check.";
      }
      step_value = static_cast<double>(step_opt.value());
    }
    double shape_size = std::floor((end_value - start_value) / step_value);
    shape_size = static_cast<int64_t>(static_cast<int64_t>(shape_size) + 1);

    std::vector<int64_t> out_shape = {shape_size};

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