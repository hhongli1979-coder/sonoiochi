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

#include "infer/grad/pooling_cell_grad.h"

#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "utils/check_convert_utils.h"
#include "mindapi/helper.h"

namespace mindspore {
namespace ops {
abstract::ShapePtr PoolingCellGradInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  auto x = input_args[kInputIndex1]->BuildShape();
  MS_EXCEPTION_IF_NULL(x);
  auto x_shape = x->cast<abstract::ShapePtr>();
  return x_shape;
}

TypePtr PoolingCellGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto x_dtype = input_args[kInputIndex1]->BuildType();
  return x_dtype;
}

AbstractBasePtr PoolingCellGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  auto types = PoolingCellGradInferType(primitive, input_args);
  auto shapes = PoolingCellGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

// AG means auto generated
class OPS_API AGPoolingCellGradInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return PoolingCellGradInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return PoolingCellGradInferType(primitive, input_args);
  }
  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return PoolingCellGradInfer(engine, primitive, input_args);
  }
};

MIND_API_OPERATOR_IMPL(PoolingCellGrad, BaseOperator);
REGISTER_PRIMITIVE_OP_INFER_IMPL(PoolingCellGrad, prim::kPrimPoolingCellGrad, AGPoolingCellGradInfer, false);
}  // namespace ops
}  // namespace mindspore
