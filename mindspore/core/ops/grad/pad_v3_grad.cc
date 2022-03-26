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
#include "ops/grad/pad_v3_grad.h"
#include "ops/op_utils.h"
#include "abstract/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
const size_t kSix = 6;
abstract::ShapePtr PadV3GradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto paddings = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(paddings);
  std::vector<int64_t> paddings_arg;
  if (paddings->isa<tensor::Tensor>()) {
    paddings_arg = CheckAndConvertUtils::CheckTensorIntValue("paddings value", paddings, prim_name);
  } else {
    paddings_arg = CheckAndConvertUtils::CheckTupleInt("paddings tuple value", paddings, prim_name);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  int64_t size = SizeToLong(paddings_arg.size());
  for (int64_t i = 0; i < size; i++) {
    if (paddings_arg[i] < 0) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << "'s "
                               << "all elements of paddings must be >= 0 but got " << paddings_arg[i];
    }
  }
  std::vector<int64_t> out_shape;
  if (size == kTwo) {
    (void)CheckAndConvertUtils::CheckInteger("input_dim when padding's size equal 2", kThree, kEqual,
                                             int64_t(x_shape.size()), prim_name);
    (void)out_shape.emplace_back(x_shape[0]);
    (void)out_shape.emplace_back(x_shape[1]);
    (void)out_shape.emplace_back(x_shape[kTwo] - paddings_arg[0] - paddings_arg[1]);
  } else if (size == kFour) {
    (void)CheckAndConvertUtils::CheckInteger("input_dim when padding's size equal 4", kFour, kEqual,
                                             int64_t(x_shape.size()), prim_name);
    (void)out_shape.emplace_back(x_shape[0]);
    (void)out_shape.emplace_back(x_shape[1]);
    (void)out_shape.emplace_back(x_shape[kTwo] - paddings_arg[kTwo] - paddings_arg[kThree]);
    (void)out_shape.emplace_back(x_shape[kThree] - paddings_arg[0] - paddings_arg[1]);
  } else if (size == kSix) {
    (void)CheckAndConvertUtils::CheckInteger("input_dim when padding's size equal 6", kFive, kEqual,
                                             int64_t(x_shape.size()), prim_name);
    (void)out_shape.emplace_back(x_shape[0]);
    (void)out_shape.emplace_back(x_shape[1]);
    (void)out_shape.emplace_back(x_shape[kTwo] - paddings_arg[kFour] - paddings_arg[kFive]);
    (void)out_shape.emplace_back(x_shape[kThree] - paddings_arg[kTwo] - paddings_arg[kThree]);
    (void)out_shape.emplace_back(x_shape[kFour] - paddings_arg[0] - paddings_arg[1]);
  } else {
    MS_EXCEPTION(ValueError) << "For " << prim_name << "'s "
                             << "paddings size must be 2,4 or 6 but got " << size;
  }
  (void)CheckAndConvertUtils::CheckPositiveVector("out_shape", out_shape, prim_name);
  auto x_shape_ptr = input_args[0]->isa<abstract::AbstractTensor>()
                       ? input_args[0]->cast<abstract::AbstractTensorPtr>()->BuildShape()
                       : input_args[0]->cast<abstract::AbstractTuplePtr>()->BuildShape();
  if (!x_shape_ptr->IsDynamic()) {
    return std::make_shared<abstract::Shape>(out_shape);
  }
  auto min_shape = out_shape;
  auto max_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kMaxShape];
  return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
}

TypePtr PadV3GradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  std::map<std::string, TypePtr> args = {{"infer", input_args[0]->BuildType()}};
  return CheckAndConvertUtils::CheckTensorTypeSame(
    args, {kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kUInt32, kUInt64, kFloat16, kFloat32, kFloat64},
    prim->name());
}
}  // namespace

MIND_API_BASE_IMPL(PadV3Grad, PrimitiveC, BaseOperator);
AbstractBasePtr PadV3GradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  const int64_t kInputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto infer_type = PadV3GradInferType(primitive, input_args);
  auto infer_shape = PadV3GradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(PadV3Grad, prim::kPrimPadV3Grad, PadV3GradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
