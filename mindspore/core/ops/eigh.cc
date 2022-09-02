/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "ops/eigh.h"
#include <map>
#include <string>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"


namespace mindspore {
namespace ops {

// 2. 匿名空间内定义算子推理需调用的函数。
namespace {

// 3. 匿名空间内定义算子输出Shape推理函数。
abstract::ShapePtr EighInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const size_t kDefalutRank = 2;
  // const size_t kBatchRank = 3;
  // const size_t kBatchIndex = 3;
  const size_t kRowIndex = 2;
  const size_t kColIndex = 1;
  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto x_shape = x_shape_map[kShape];
  if (x_shape.size() < kDefalutRank) {
    MS_EXCEPTION(ValueError) << "For Eigh, the rank of x must be equal or greater than 2"
                             << ", while got x rank " << x_shape.size() << ".";
  }
  int64_t rank = x_shape.size();
  if (rank == kDefalutRank) {
    if (x_shape[rank - kRowIndex] != x_shape[rank - kColIndex]) {
      MS_EXCEPTION(ValueError) << "For Eigh, x should be square"
                               << ", but got " << x_shape[rank - kRowIndex] << " × " << x_shape[rank - kColIndex]
                               << " matrix.";
    }
  } else {
    if (x_shape[rank - kRowIndex] != x_shape[rank - kColIndex]) {
      MS_EXCEPTION(ValueError) << "For Eigh, x should be batch squares"
                               << ", but got batch " << x_shape[rank - kRowIndex] << " × "
                               << x_shape[rank - kColIndex] << " matrices.";
    }
  }

  auto op_name = primitive->name();
  auto uplo = GetValue<std::vector<int64_t>>(primitive->GetAttr("uplo"));
  (void)CheckAndConvertUtils::CheckValue<size_t>("length of uplo", uplo.size(), kGreaterEqual, 1, op_name);
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  if (shape_map.empty()) {
    // Scalar input, has no shape
    return std::make_shared<abstract::Shape>(std::vector<int64_t>());
  }
  auto in_shape = shape_map[kShape];
  auto min_shape = shape_map[kMinShape];
  auto max_shape = shape_map[kMaxShape];
  auto rank2 = SizeToLong(in_shape.size());
  for (auto &item : uplo) {
    CheckAndConvertUtils::CheckInRange<int64_t>("uplo", item, kIncludeLeft, {-rank2, rank2}, op_name);
  }
  if (min_shape.size() != 0 && max_shape.size() != 0) {
    return std::make_shared<abstract::Shape>(in_shape, min_shape, max_shape);
  }
  return std::make_shared<abstract::Shape>(in_shape);
}

// 4. 匿名空间内定义算子输出Type推理函数
TypePtr EighInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
    MS_LOG(EXCEPTION) << "For '" << prim->name()
                      << ", the input args used for infer shape and type is necessary, but missing it.";
  }
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  return CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, prim->name());
}
}  // namespace

// 1. 实现类外算子推理函数。
AbstractBasePtr EighInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  // 如果将Infer函数直接放在MakeAbstract中，由于编译器差异会导致两个函数执行顺序有差异，一般情况下要求先校验type再校验shape。 
  // 因此为了保证执行顺序的确定性，建议先单独调用InferType、InferShape, 然后再用MakeAbstract对返回值进行包装。
  MS_EXCEPTION_IF_NULL(primitive);
  // 定义输入个数的常量值
  const int64_t kInputsNum = 1;
  // 校验输入个数
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputsNum, primitive->name());
  auto infer_type = EighInferType(primitive, input_args);
  auto infer_shape = EighInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

// 5. 宏定义 MIND_API_OPERATOR_IMPL用于注册算子继承关系，REGISTER_PRIMITIVE_EVAL_IMPL 用于注册算子推理函数
MIND_API_OPERATOR_IMPL(Eigh, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(Eigh, prim::kPrimEigh, EighInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
