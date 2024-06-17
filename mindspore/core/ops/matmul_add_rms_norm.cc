/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "ops/matmul_add_rms_norm.h"

#include <memory>
#include <set>
#include <vector>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/nn_ops.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "utils/shape_utils.h"
#include "mindspore/core/ops/math_ops.h"

namespace mindspore {
namespace ops {
namespace {
BaseShapePtr MatmulAddRmsNormInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->GetShape())[kShape];
  auto y_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->GetShape())[kShape];
  auto z_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->GetShape())[kShape];
  auto gamma_shape_ptr = input_args[kInputIndex3]->GetShape();
  auto gamma_shape = gamma_shape_ptr->GetShapeVector();
  const size_t x_rank = x_shape.size();
  const size_t y_rank = y_shape.size();
  const size_t z_rank = z_shape.size();

  MS_CHECK_VALUE(x_rank != 0 && x_rank == y_rank && x_rank == z_rank,
                 CheckAndConvertUtils::FormatCommMsg("For 'MatmulAddRmsNorm', all inputs must have the same rank."));
  MS_CHECK_VALUE(!gamma_shape.empty(),
                 CheckAndConvertUtils::FormatCommMsg("For 'MatmulAddRmsNorm', evaluator gamma can not be an AbstractScalar."));

  if (IsDynamicRank(x_shape) || IsDynamicRank(y_shape) || IsDynamicRank(gamma_shape)) {
    auto any_shape =
      std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
    std::vector<BaseShapePtr> shapes_list = {any_shape, any_shape, any_shape};
    return std::make_shared<abstract::TupleShape>(shapes_list);
  }

  bool trans_a = primitive->HasAttr("trans_a") ? GetValue<bool>(primitive->GetAttr("trans_a")) : false;
  bool trans_b = primitive->HasAttr("trans_b") ? GetValue<bool>(primitive->GetAttr("trans_b")) : true;
  auto m = (!trans_a) ? x_shape[0] : x_shape[1];
  auto k = (!trans_a) ? x_shape[1] : x_shape[0];
  auto k0 = (!trans_b) ? y_shape[0] : y_shape[1];
  auto n0 = (!trans_b) ? y_shape[1] : y_shape[0];
  auto m1 = z_shape[0];
  auto n1 = z_shape[1];
  MS_CHECK_VALUE(
    k == k0 && m == m1 && n0 == n1,
    CheckAndConvertUtils::FormatCommMsg("For 'MatmulAddRmsNorm', the K axis of all inputs must have the same length."));

  ShapeVector output_shape = {m, n0};
  auto rstd_shape = output_shape;
  rstd_shape[output_shape.size() - 1] = 1;
  std::vector<BaseShapePtr> shapes_list;
  (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(output_shape));
  (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(output_shape));
  (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(rstd_shape));

  return std::make_shared<abstract::TupleShape>(shapes_list);
}

TypePtr MatmulAddRmsNormInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::vector<TypePtr> types_list;

  auto matmul_type = input_args[kInputIndex0]->GetType();
  auto rmsnorm_type = input_args[kInputIndex2]->GetType();
  types_list = {matmul_type, rmsnorm_type, kFloat32};

  return std::make_shared<Tuple>(types_list);
}
}  // namespace

MIND_API_OPERATOR_IMPL(MatmulAddRmsNorm, BaseOperator);
AbstractBasePtr MatmulAddRmsNormInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto output_type = MatmulAddRmsNormInferType(primitive, input_args);
  auto output_shape = MatmulAddRmsNormInferShape(primitive, input_args);
  return abstract::MakeAbstract(output_shape, output_type);
}

// AG means auto generated
class MIND_API AGMatmulAddRmsNormInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return MatmulAddRmsNormInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return MatmulAddRmsNormInferType(primitive, input_args);
  }
  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return MatmulAddRmsNormInfer(engine, primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(MatmulAddRmsNorm, prim::kPrimMatmulAddRmsNorm, AGMatmulAddRmsNormInfer, false);

}  // namespace ops
}  // namespace mindspore
