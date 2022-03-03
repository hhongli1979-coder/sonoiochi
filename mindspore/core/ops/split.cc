/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include <set>
#include "ops/split.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 1L, prim_name);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_rank = SizeToLong(x_shape.size());
  (void)CheckAndConvertUtils::CheckInteger("x_rank", x_rank, kGreaterEqual, 1, prim_name);
  auto axis = GetValue<int64_t>(primitive->GetAttr("axis"));
  CheckAndConvertUtils::CheckInRange("axis", axis, kIncludeLeft, {-x_rank, x_rank}, prim_name);
  if (axis < 0) {
    axis += x_rank;
  }
  auto shape_of_axis = x_shape[LongToSize(axis)];
  auto output_num = GetValue<int64_t>(primitive->GetAttr("output_num"));
  (void)CheckAndConvertUtils::CheckInteger("output_num", output_num, kGreaterEqual, 1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("size_splits", shape_of_axis % output_num, kEqual, 0, prim_name);
  auto size_splits = shape_of_axis / output_num;
  Split temp;
  std::vector<int64_t> size_splits_;
  for (int64_t i = 0; i < output_num; i++) {
    size_splits_.push_back(size_splits);
  }
  temp.set_size_splits(size_splits_);
  std::vector<abstract::BaseShapePtr> shape_tuple;
  for (int64_t i = 0; i < output_num; i++) {
    auto shape = x_shape;
    shape[axis] = size_splits;
    abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(shape);
    shape_tuple.push_back(out_shape);
  }
  return std::make_shared<abstract::TupleShape>(shape_tuple);
}

TuplePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto output_num = GetValue<int64_t>(prim->GetAttr("output_num"));
  auto infer_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(infer_type);
  const std::set<TypePtr> valid_types = {kInt8,   kInt16,   kInt32,   kInt64,   kUInt8,     kUInt16,     kUInt32,
                                         kUInt64, kFloat16, kFloat32, kFloat64, kComplex64, kComplex128, kBool};
  auto type = CheckAndConvertUtils::CheckTensorTypeValid("x", infer_type, valid_types, prim->name());
  std::vector<TypePtr> type_tuple;
  for (int64_t i = 0; i < output_num; i++) {
    type_tuple.push_back(type);
  }
  return std::make_shared<Tuple>(type_tuple);
}
}  // namespace

void Split::Init(const int64_t axis, const int64_t output_num) {
  this->set_axis(axis);
  this->set_output_num(output_num);
}

void Split::set_size_splits(const std::vector<int64_t> &size_splits) {
  (void)this->AddAttr(kSizeSplits, MakeValue(size_splits));
}
void Split::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, MakeValue(axis)); }
void Split::set_output_num(const int64_t output_num) { (void)this->AddAttr(kOutputNum, MakeValue(output_num)); }

std::vector<int64_t> Split::get_size_splits() const {
  auto value_ptr = GetAttr(kSizeSplits);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

int64_t Split::get_axis() const {
  auto value_ptr = GetAttr(kAxis);
  return GetValue<int64_t>(value_ptr);
}

int64_t Split::get_output_num() const {
  auto value_ptr = GetAttr(kOutputNum);
  return GetValue<int64_t>(value_ptr);
}

AbstractBasePtr SplitInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto infertype = InferType(primitive, input_args);
  auto infershape = InferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Split, prim::kPrimSplit, SplitInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
