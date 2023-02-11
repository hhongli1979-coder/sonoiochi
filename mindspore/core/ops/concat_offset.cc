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

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include "ops/concat_offset.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
BaseShapePtr ConcatOffsetInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto input_x = input_args[kInputIndex0];
  MS_EXCEPTION_IF_NULL(input_x);
  const int64_t kNumOne = 1;
  // check x shape and infer y shape
  auto elements = input_x->isa<abstract::AbstractTuple>() ? input_x->cast<abstract::AbstractTuplePtr>()->elements()
                                                          : input_x->cast<abstract::AbstractListPtr>()->elements();
  auto x_num = SizeToLong(elements.size());
  auto element0 = elements[0]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(element0);
  auto element0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(element0->BuildShape())[kShape];
  if (IsDynamic(element0_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
  }
  (void)CheckAndConvertUtils::CheckInteger("input x tensor0 shape rank", SizeToLong(element0_shape.size()),
                                           kGreaterEqual, kNumOne, prim_name);
  auto element0_numelement = element0_shape[0];
  (void)CheckAndConvertUtils::CheckInteger("tensor num in input x tensor0", SizeToLong(element0_numelement),
                                           kGreaterEqual, kNumOne, prim_name);
  auto element0_rank = element0_shape.size();
  // check axis value
  auto axis_temp = GetValue<int64_t>(primitive->GetAttr(kAxis));
  CheckAndConvertUtils::CheckInRange<int64_t>("ConcatOffset axis", axis_temp, kIncludeBoth,
                                              {-SizeToLong(element0_rank), SizeToLong(element0_rank) - kNumOne},
                                              prim_name);
  for (size_t i = 1; i < elements.size(); ++i) {
    std::string elementi = "tensor" + std::to_string(i);
    auto elementi_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(elements[i]->BuildShape())[kShape];
    auto elementi_rank = elementi_shape.size();
    (void)CheckAndConvertUtils::CheckInteger("input x " + elementi + " shape rank", SizeToLong(elementi_rank),
                                             kGreaterEqual, kNumOne, prim_name);
  }
  std::vector<int64_t> out_shape;
  (void)out_shape.emplace_back(x_num);
  (void)out_shape.emplace_back(element0_rank);
  return std::make_shared<abstract::Shape>(std::vector<int64_t>{out_shape});
}

TypePtr ConcatOffsetInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  // check x type and infer y type
  auto input_x = input_args[kInputIndex0];
  if (!input_x->isa<abstract::AbstractTuple>() && !input_x->isa<abstract::AbstractList>()) {
    MS_EXCEPTION(TypeError) << "For '" << prim_name
                            << "', the input x must be a list or tuple of tensors. But got: " << input_x->ToString()
                            << ".";
  }
  auto elements = input_x->isa<abstract::AbstractTuple>() ? input_x->cast<abstract::AbstractTuplePtr>()->elements()
                                                          : input_x->cast<abstract::AbstractListPtr>()->elements();
  std::map<std::string, TypePtr> types;
  for (size_t i = 0; i < elements.size(); ++i) {
    std::string elementi = "x" + std::to_string(i);
    (void)types.emplace(elementi, elements[i]->BuildType());
  }
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types_with_bool, prim_name);
  return std::make_shared<TensorType>(kInt32);
}
}  // namespace

AbstractBasePtr ConcatOffsetInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  const int64_t kInputNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = ConcatOffsetInferType(primitive, input_args);
  auto infer_shape = ConcatOffsetInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

void ConcatOffset::Init(int64_t N, int64_t axis) { set_axis(axis); }

void ConcatOffset::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, api::MakeValue(axis)); }

int64_t ConcatOffset::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }

MIND_API_OPERATOR_IMPL(ConcatOffset, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(ConcatOffset, prim::kPrimConcatOffset, ConcatOffsetInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
