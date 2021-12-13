/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "ops/hamming_window.h"

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 128 * 1024 * 1024;
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto length_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto length_size = length_shape.size();
  const int64_t length_dim = 1;
  CheckAndConvertUtils::CheckInteger("length dim", length_size, kEqual, length_dim, "HammingWindow");
  if (input_args[0]->isa<abstract::AbstractTensor>() && !input_args[0]->BuildValue()->isa<AnyValue>() &&
      !input_args[0]->BuildValue()->isa<None>()) {
    auto length = input_args[0]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(length);
    auto length_value_ptr = length->BuildValue();
    MS_EXCEPTION_IF_NULL(length_value_ptr);
    auto length_tensor = length_value_ptr->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(length_tensor);
    auto input_type = input_args[0]->BuildType();
    MS_EXCEPTION_IF_NULL(input_type);
    auto input_type_id = input_type->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(input_type_id);
    auto input_type_element = input_type_id->element();
    MS_EXCEPTION_IF_NULL(input_type_element);
    auto input_type_value = input_type_element->type_id();
    std::vector<int64_t> out_shape;
    int64_t length_value = 0;
    switch (input_type_value) {
      case kNumberTypeInt8: {
        length_value = static_cast<int64_t>(*reinterpret_cast<int8_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeInt16: {
        length_value = static_cast<int64_t>(*reinterpret_cast<int16_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeInt32: {
        length_value = static_cast<int64_t>(*reinterpret_cast<int32_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeInt64: {
        length_value = static_cast<int64_t>(*reinterpret_cast<int64_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeUInt8: {
        length_value = static_cast<int64_t>(*reinterpret_cast<uint8_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeUInt16: {
        length_value = static_cast<int64_t>(*reinterpret_cast<uint16_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeUInt32: {
        length_value = static_cast<int64_t>(*reinterpret_cast<uint32_t *>(length_tensor->data_c()));
        break;
      }
      case kNumberTypeUInt64: {
        length_value = static_cast<int64_t>(*reinterpret_cast<uint64_t *>(length_tensor->data_c()));
        break;
      }
      default: {
        MS_EXCEPTION(TypeError) << "HammingWindow input length unsupported data type: " << length_tensor->ToString();
      }
    }
    CheckAndConvertUtils::CheckInteger("length value", length_value, kGreaterEqual, 0, "HammingWindow");
    out_shape.push_back(length_value);
    return std::make_shared<abstract::Shape>(out_shape);
  } else {
    std::vector<int64_t> out_shape = {abstract::Shape::SHP_ANY};
    std::vector<int64_t> infer_shape_min = {0};
    std::vector<int64_t> infer_shape_max = {MAX_LEN};
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  const std::set<TypePtr> valid_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kUInt32, kUInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("length", input_type, valid_types, "HammingWindow");
  auto dtype_attr = primitive->GetAttr("dtype");
  MS_EXCEPTION_IF_NULL(dtype_attr);
  int64_t dtype_value = GetValue<int64_t>(dtype_attr);
  const int64_t kFloat16Enum = 1;
  const int64_t kFloat32Enum = 0;
  const int64_t kFloat64Enum = 11;
  switch (dtype_value) {
    case kFloat16Enum: {
      return kFloat16;
    }
    case kFloat32Enum: {
      return kFloat32;
    }
    case kFloat64Enum: {
      return kFloat64;
    }
    default:
      MS_EXCEPTION(ValueError) << "HammingWindow attr dtype unsupported value: " << dtype_value;
  }
}
}  // namespace

AbstractBasePtr HammingWindowInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = InferType(primitive, input_args);
  auto infer_shape = InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(HammingWindow, prim::kPrimHammingWindow, HammingWindowInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
