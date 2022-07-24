/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include <map>
#include <string>
#include "ops/concat_offset_v1.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr ConcatOffsetV1InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kZeroNum = 0;
  const int64_t kOneNum = 1;
  const int64_t kTwoNum = 2;
  // check axis shape
  auto axis = input_args[0]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(axis);
  auto axis_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(axis->BuildShape())[kShape];
  auto axis_rank = axis_shape.size();
  (void)CheckAndConvertUtils::CheckInteger("ConcatOffsetV1 axis shape rank", SizeToLong(axis_rank), kEqual, kZeroNum,
                                           prim_name);
  // check input_x shape and infer output shape
  auto input_x_shape_ptr = input_args[1]->isa<abstract::AbstractTuple>()
                       ? input_args[1]->cast<abstract::AbstractTuplePtr>()->BuildShape()
                       : input_args[1]->cast<abstract::AbstractListPtr>()->BuildShape();
  auto elements = input_args[1]->isa<abstract::AbstractTuple>()
                    ? input_args[1]->cast<abstract::AbstractTuplePtr>()->elements()
                    : input_args[1]->cast<abstract::AbstractListPtr>()->elements();
  (void)CheckAndConvertUtils::CheckInteger("ConcatOffsetV1 element num", SizeToLong(elements.size()), kGreaterEqual, kTwoNum,
                                           prim_name);
  (void)primitive->AddAttr("N", MakeValue(SizeToLong(elements.size())));
  (void)primitive->AddAttr("inputNums", MakeValue(SizeToLong(elements.size())));
  auto element0 = elements[0]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(element0);
  auto element0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(element0->BuildShape())[kShape];
  auto element0_rank = element0_shape.size();
  (void)CheckAndConvertUtils::CheckInteger("ConcatOffsetV1 element0 shape rank", SizeToLong(element0_rank), kEqual, kOneNum,
                                           prim_name);
  auto element0_numelement = element0_shape[0];
  (void)CheckAndConvertUtils::CheckInteger("Element num in first element", SizeToLong(element0_numelement), kGreaterEqual, kOneNum,
                                           prim_name);
  for (size_t i = 1; i < elements.size(); ++i) {
    std::string elementi = "element" + std::to_string(i);
    auto elementi_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(elements[i]->BuildShape())[kShape];
    auto elementi_rank = elementi_shape.size();
    (void)CheckAndConvertUtils::CheckInteger(elementi + " shape rank", SizeToLong(elementi_rank), kEqual, kOneNum,
                                           prim_name);
    auto elementi_numelement = elementi_shape[0];
    if (elementi_numelement != element0_numelement) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', element " << i
                               << " shape in input should match with first element, but it can not.";
    }
  }
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>(elements.size(), element0->BuildShape()));
}

TuplePtr ConcatOffsetV1InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const std::set<TypePtr> valid_types = {kInt32};
  // check axis type
  (void)CheckAndConvertUtils::CheckTensorTypeValid("axis", input_args[0]->BuildType(), valid_types, prim_name);
  // check input_x type and infer output type
  if (!input_args[1]->isa<abstract::AbstractTuple>() && !input_args[1]->isa<abstract::AbstractList>()) {
    MS_EXCEPTION(TypeError) << "The input of ConcatOffsetV1 must be list or tuple of tensors.";
  }
  auto elements = input_args[1]->isa<abstract::AbstractTuple>()
                    ? input_args[1]->cast<abstract::AbstractTuplePtr>()->elements()
                    : input_args[1]->cast<abstract::AbstractListPtr>()->elements();
  std::map<std::string, TypePtr> types;
  for (size_t i = 0; i < elements.size(); ++i) {
    std::string elementi = "element" + std::to_string(i);
    (void)types.emplace(elementi, elements[i]->BuildType());
  }
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>(elements.size(), elements[0]->BuildType()));
}
}  // namespace

AbstractBasePtr ConcatOffsetV1Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  const int64_t kInputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = ConcatOffsetV1InferType(primitive, input_args);
  auto infer_shape = ConcatOffsetV1InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(ConcatOffsetV1, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(ConcatOffsetV1, prim::kPrimConcatOffsetV1, ConcatOffsetV1Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
