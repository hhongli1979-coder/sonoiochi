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
#include "ops/resize_bilinear.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 1;
  const int64_t kShapeSize = 4;
  const int64_t kShapeIndex0 = 0;
  const int64_t kShapeIndex1 = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, kInputIndex0);
  auto input_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, kInputIndex0);
  MS_EXCEPTION_IF_NULL(input_shape_ptr);
  ShapeVector input_shape = input_shape_ptr->shape();
  (void)CheckAndConvertUtils::CheckInteger("input rank", SizeToLong(input_shape.size()), kEqual, kShapeSize, prim_name);
  if (input_shape_ptr->IsDynamic()) {
    ShapeVector input_min_shape = input_shape_ptr->min_shape();
    ShapeVector input_max_shape = input_shape_ptr->max_shape();
    ShapeVector out_shape = {input_shape[kShapeIndex0], input_shape[kShapeIndex1]};
    ShapeVector out_min_shape = {input_min_shape[kShapeIndex0], input_min_shape[kShapeIndex1]};
    ShapeVector out_max_shape = {input_max_shape[kShapeIndex0], input_max_shape[kShapeIndex1]};
    auto size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kSize));
    (void)out_shape.insert(out_shape.end(), size.begin(), size.end());
    (void)out_min_shape.insert(out_min_shape.end(), size.begin(), size.end());
    (void)out_max_shape.insert(out_max_shape.end(), size.begin(), size.end());
    return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);
  } else {
    ShapeVector out_shape = {input_shape[kShapeIndex0], input_shape[kShapeIndex1]};
    auto size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kSize));
    (void)out_shape.insert(out_shape.end(), size.begin(), size.end());
    return std::make_shared<abstract::Shape>(out_shape);
  }
}

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t kInputNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, kInputIndex0);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto base_type = input_args[kInputIndex0]->BuildType();
  MS_EXCEPTION_IF_NULL(base_type);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_type", base_type, valid_types, prim_name);
  return base_type;
}
}  // namespace

void ResizeBilinear::set_size(const std::vector<int64_t> &size) { (void)this->AddAttr(kSize, MakeValue(size)); }

std::vector<int64_t> ResizeBilinear::get_size() const { return GetValue<std::vector<int64_t>>(GetAttr(kSize)); }

void ResizeBilinear::set_align_corners(const bool align_corners) {
  (void)this->AddAttr(kAlignCorners, MakeValue(align_corners));
}

bool ResizeBilinear::get_align_corners() const {
  auto value_ptr = GetAttr(kAlignCorners);
  return GetValue<bool>(value_ptr);
}

void ResizeBilinear::Init(const std::vector<int64_t> &size, const bool align_corners) {
  this->set_size(size);
  this->set_align_corners(align_corners);
}

AbstractBasePtr ResizeBilinearInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
  auto type = InferType(primitive, input_args);
  auto shape = InferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ResizeBilinear, prim::kPrimResizeBilinear, ResizeBilinearInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
