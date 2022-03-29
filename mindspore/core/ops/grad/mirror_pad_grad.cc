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
#include <utility>
#include "ops/grad/mirror_pad_grad.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MirrorPadGradInferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto paddings = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(paddings);
  auto paddings_arg = CheckAndConvertUtils::CheckTensorIntValue("paddings value", paddings, prim_name);
  std::vector<std::pair<int64_t, int64_t>> paddings_attr;
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_min_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kMinShape];
  auto x_max_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kMaxShape];
  constexpr size_t kTwo = 2;
  for (size_t i = 0; i < paddings_arg.size(); i = i + kTwo) {
    paddings_attr.push_back(std::make_pair(paddings_arg[LongToSize(i)], paddings_arg[LongToSize(i + 1)]));
  }
  (void)CheckAndConvertUtils::CheckInteger("paddings_size", SizeToLong(paddings_attr.size()), kEqual,
                                           int64_t(x_shape.size()), prim_name);
  int64_t size = SizeToLong(x_shape.size());
  for (int64_t i = 0; i < size; i++) {
    if (paddings_attr[LongToSize(i)].first < 0 || paddings_attr[LongToSize(i)].second < 0) {
      MS_LOG_ERROR << "All elements of paddings must be >= 0.";
    }
  }
  std::vector<int64_t> out_shape;
  for (size_t i = 0; i < x_shape.size(); i++) {
    (void)out_shape.emplace_back(x_shape[LongToSize(i)] - paddings_attr[LongToSize(i)].first -
                                 paddings_attr[LongToSize(i)].second);
  }
  if (!x_min_shape.empty() && !x_max_shape.empty()) {
    std::vector<int64_t> min_shape;
    std::vector<int64_t> max_shape;
    for (size_t i = 0; i < x_shape.size(); i++) {
      (void)min_shape.emplace_back(x_shape[LongToSize(i)] - paddings_attr[LongToSize(i)].first -
                                   paddings_attr[LongToSize(i)].second);
      (void)max_shape.emplace_back(x_shape[LongToSize(i)] - paddings_attr[LongToSize(i)].first -
                                   paddings_attr[LongToSize(i)].second);
    }
    return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
  } else {
    return std::make_shared<abstract::Shape>(out_shape);
  }
}

TypePtr MirrorPadGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  std::map<std::string, TypePtr> args = {{"infer", input_args[0]->BuildType()}};
  return CheckAndConvertUtils::CheckTensorTypeSame(args,
                                                   {kInt, kInt8, kInt16, kInt32, kInt64, kUInt, kUInt8, kUInt16, kFloat,
                                                    kFloat16, kFloat32, kFloat64, kComplex64, kComplex128},
                                                   prim->name());
}
}  // namespace

MIND_API_BASE_IMPL(MirrorPadGrad, PrimitiveC, BaseOperator);
AbstractBasePtr MirrorPadGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = MirrorPadGradInferType(primitive, input_args);
  auto infer_shape = MirrorPadGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(MirrorPadGrad, prim::kPrimMirrorPadGrad, MirrorPadGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
