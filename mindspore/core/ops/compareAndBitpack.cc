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
#include <vector>
#include <map>
#include <set>
#include <string>

#include "ops/compareAndBitpack.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  std::cout << "here1";
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto threshold_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto x_rank = SizeToLong(x_shape.size());

  // check `threshold`'s shape is as same 'x'.
  for (int dim = 0; dim < x_rank; dim = dim + 1) {
      (void)CheckAndConvertUtils::Check("x dim", x_shape[dim], kEqual, "threshold dim", threshold_shape[dim], primitive->name());
  }

  // check the innermost dimension of `x`'s shape is disvisible by 8.
  (void)CheckAndConvertUtils::Check("x inermost dimension % 8", x_shape[x_rank-1]%8, kEqual, "0", 0, primitive->name());

  std::vector<int64_t> out_shape;
  for (int dim = 0; dim < x_rank - 1; dim = dim + 1) {
    (void)out_shape.emplace_back( x_shape[dim]);
  }
  (void)out_shape.emplace_back( x_shape[x_rank-1]/8);
  auto return_shape = out_shape;
  return std::make_shared<abstract::Shape>(return_shape);
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout << "here infer type";
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> valid_types = {kBool, kFloat16, kFloat32, kFloat64, kInt8, kInt16, kInt32, kInt64};
  std::map<std::string, TypePtr> types;
  (void)types.emplace("element0", input_args[kInputIndex0]->BuildType());
  (void)types.emplace("element1", input_args[kInputIndex1]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, primitive->name());
  return kUInt8;
}
}  // namespace

AbstractBasePtr CompareAndBitpackInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  std::cout << "here infer?";
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                    InferShape(primitive, input_args)->shape());
}

REGISTER_PRIMITIVE_EVAL_IMPL(CompareAndBitpack, prim::kPrimCompareAndBitpack, CompareAndBitpackInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore