/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/crop_and_resize.h"
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kLimitValue2 = 2;
constexpr int64_t kLimitValue4 = 4;
constexpr size_t kCropAndResizeInputSize = 4;
abstract::ShapePtr CropAndResizeInferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_CHECK_FAIL(input_args.size() == kCropAndResizeInputSize,
                             "CropAndResize's input size should be 4 but got " + std::to_string(input_args.size()));
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex0]->BuildShape()->isa<abstract::Shape>(), "x's shape wrong.");
  auto x_shape_element = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  auto x_shape = x_shape_element->shape();
  CheckAndConvertUtils::Check("x rank", SizeToLong(x_shape.size()), kEqual, kLimitValue4, prim_name);

  MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex1]->BuildShape()->isa<abstract::Shape>(), "boxes's shape wrong.");
  auto boxes_shape_element = input_args[kInputIndex1]->BuildShape()->cast<abstract::ShapePtr>();
  auto boxes_shape = boxes_shape_element->shape();
  CheckAndConvertUtils::Check("boxes rank", SizeToLong(boxes_shape.size()), kEqual, kLimitValue2, prim_name);
  CheckAndConvertUtils::Check("boxes' second dim", boxes_shape[1], kEqual, kLimitValue4, prim_name);

  MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex2]->BuildShape()->isa<abstract::Shape>(),
                             "box_index's shape wrong.");
  auto box_index_shape_element = input_args[kInputIndex2]->BuildShape()->cast<abstract::ShapePtr>();
  auto box_index_shape = box_index_shape_element->shape();
  CheckAndConvertUtils::Check("box_index rank", SizeToLong(box_index_shape.size()), kEqual, 1, prim_name);
  MS_EXCEPTION_IF_CHECK_FAIL(boxes_shape[0] == box_index_shape[0],
                             "boxes' first dim should be equal to that of box_index.");

  (void)CheckAndConvertUtils::CheckTypeValid("crop_size", input_args[kInputIndex3]->BuildType(), {kTuple}, prim_name);
  auto crop_size_type = input_args[kInputIndex3]->BuildType()->cast<TuplePtr>();
  CheckAndConvertUtils::Check("crop_size length", SizeToLong(crop_size_type->size()), kEqual, kLimitValue2, prim_name);
  auto crop_size_data_type = crop_size_type->elements()[0];
  MS_EXCEPTION_IF_CHECK_FAIL(crop_size_data_type == crop_size_type->elements()[1],
                             "crop_size's two data_type should be same");
  (void)CheckAndConvertUtils::CheckTypeValid("crop_size first data_type", crop_size_data_type, {kInt32, kInt64},
                                             prim_name);
  auto crop_size_abstract_tuple = input_args[kInputIndex3]->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_CHECK_FAIL(crop_size_abstract_tuple != nullptr, "crop_size should be a constant tuple.");
  auto crop_size_value_ptr = crop_size_abstract_tuple->BuildValue();
  MS_EXCEPTION_IF_CHECK_FAIL(crop_size_value_ptr != nullptr, "crop_size should be a constant tuple.");
  auto crop_size_tuple = crop_size_value_ptr->cast<ValueTuplePtr>();
  MS_EXCEPTION_IF_CHECK_FAIL(crop_size_tuple != nullptr, "crop_size should be a constant tuple.");
  int64_t crop_height = 0;
  int64_t crop_width = 0;
  if (IsIdentidityOrSubclass(crop_size_data_type, kInt32)) {
    auto crop_size_data = GetValue<std::vector<int32_t>>(crop_size_tuple);
    CheckAndConvertUtils::Check("crop_size length", SizeToLong(crop_size_data.size()), kEqual, kLimitValue2, prim_name);
    crop_height = crop_size_data[0];
    crop_width = crop_size_data[1];
  } else if (IsIdentidityOrSubclass(crop_size_data_type, kInt64)) {
    auto crop_size_data = GetValue<std::vector<int64_t>>(crop_size_tuple);
    CheckAndConvertUtils::Check("crop_size length", SizeToLong(crop_size_data.size()), kEqual, kLimitValue2, prim_name);
    crop_height = crop_size_data[0];
    crop_width = crop_size_data[1];
  } else {
    MS_LOG(EXCEPTION) << "crop_size's data_type is invalid, which should be int32 or int64, but now is "
                      << crop_size_data_type->ToString();
  }

  ShapeVector out_shape = {boxes_shape[0], crop_height, crop_width, x_shape.back()};
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto is_ascend = (context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice);
  if (is_ascend) {
    out_shape = {boxes_shape[0], x_shape[1], crop_height, crop_width};
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr CropAndResizeInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_CHECK_FAIL(input_args.size() == kCropAndResizeInputSize,
                             "CropAndResize's input size should be 4 but got " + std::to_string(input_args.size()));
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  (void)CheckAndConvertUtils::CheckTensorTypeValid(
    "x", input_args[kInputIndex0]->BuildType(),
    {kInt8, kInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64, kUInt8, kUInt16}, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("boxes", input_args[kInputIndex1]->BuildType(), {kFloat32},
                                                   prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("box_index", input_args[kInputIndex2]->BuildType(), {kInt32},
                                                   prim_name);
  return kFloat32;
}
}  // namespace

void CropAndResize::Init(ResizeMethod method, float extrapolation_value) {
  this->set_method(method);
  this->set_extrapolation_value(extrapolation_value);
}

void CropAndResize::set_method(ResizeMethod method) {
  auto swi = (int64_t)method;
  (void)this->AddAttr(kMethod, api::MakeValue(swi));
}

void CropAndResize::set_extrapolation_value(float extrapolation_value) {
  (void)this->AddAttr(kExtrapolationValue, api::MakeValue(extrapolation_value));
}

ResizeMethod CropAndResize::get_method() const {
  auto value_ptr = GetAttr(kMethod);
  return ResizeMethod(GetValue<int64_t>(value_ptr));
}

float CropAndResize::get_extrapolation_value() const {
  auto value_ptr = GetAttr(kExtrapolationValue);
  return GetValue<float>(value_ptr);
}

AbstractBasePtr CropAndResizeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = CropAndResizeInferType(primitive, input_args);
  auto infer_shape = CropAndResizeInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(CropAndResize, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(CropAndResize, prim::kPrimCropAndResize, CropAndResizeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
