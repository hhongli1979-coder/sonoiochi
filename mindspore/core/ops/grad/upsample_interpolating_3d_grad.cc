/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include <cmath>
#include <utility>
#include <vector>

#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/value.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/base/types.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/image_ops.h"
#include "ops/grad/upsample_nearest_3d_grad.h"
#include "ops/grad/upsample_trilinear_3d_grad.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "ops/upsample_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kUpsample3DGradMinInputNum = 3;
const int64_t kVALUE_1 = 1;
const int64_t kVALUE_2 = 2;
const int64_t kVALUE_3 = 3;
const int64_t kVALUE_4 = 4;
const int64_t kVALUE_5 = 5;

void UpsampleInterpolating3DGradCheck(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                                      const ShapeVector &grad_shape, const ShapeVector &input_size) {
  auto y_shape = InferShapeFromSizeOrScales(primitive, input_args, std::make_pair(2, 3), input_size);
  bool shape_error = false;
  const size_t shape_dims = 5;
  for (size_t i = 0; i < shape_dims; i++) {
    if (y_shape[i] != abstract::TensorShape::kShapeDimAny && grad_shape[i] != abstract::TensorShape::kShapeDimAny &&
        y_shape[i] != grad_shape[i]) {
      shape_error = true;
      break;
    }
  }
  if (shape_error) {
    const auto &prim_name = primitive->name();
    MS_EXCEPTION(ValueError) << "For '" << prim_name
                             << "', The shape of grad, which should be the same as that of output, is "
                             << input_args[kInputIndex0]->GetShape()->ToString() << ", but the shape of output is ("
                             << VectorToString(y_shape) << ".";
  }
}

abstract::ShapePtr UpsampleInterpolating3DGradInferShape(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kUpsample3DGradMinInputNum, prim_name);
  for (auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  auto grad_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  if (!IsDynamicRank(grad_shape)) {
    (void)CheckAndConvertUtils::CheckInteger("the rank of grad_output", SizeToLong(grad_shape.size()), kEqual, kVALUE_5,
                                             prim_name);
  }

  auto input_size_ptr = input_args[kInputIndex1]->GetValue();
  MS_EXCEPTION_IF_NULL(input_size_ptr);
  auto input_size = GetShapeValue(primitive, input_args[kInputIndex1]);
  if (IsValueKnown(input_size_ptr)) {
    (void)CheckAndConvertUtils::CheckPositiveVector("input_size", input_size, prim_name);
  }
  if (!IsDynamicRank(input_size)) {
    (void)CheckAndConvertUtils::CheckInteger("the elements number of input_size", SizeToLong(input_size.size()), kEqual,
                                             kVALUE_5, prim_name);
  }
  UpsampleInterpolating3DGradCheck(primitive, input_args, grad_shape, input_size);

  // Return the dinput shape
  return std::make_shared<abstract::TensorShape>(std::move(input_size));
}

TypePtr UpsampleInterpolating3DGradInferType(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  std::set<TypePtr> valid_types(common_float_types);
  if (prim_name == "UpsampleNearest3DGrad") {
    (void)valid_types.insert(kUInt8);
  }
  auto grad_arg = input_args.at(kInputIndex0);
  MS_EXCEPTION_IF_NULL(grad_arg);
  TypePtr grad_type = grad_arg->GetType();
  return CheckAndConvertUtils::CheckTensorTypeValid("grad", grad_type, valid_types, prim_name);
}
}  // namespace

AbstractBasePtr UpsampleInterpolating3DGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_types = UpsampleInterpolating3DGradInferType(primitive, input_args);
  auto infer_shapes = UpsampleInterpolating3DGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shapes, infer_types);
}

bool UpsampleTrilinear3DGrad::get_align_corners() const {
  auto value_ptr = this->GetAttr("align_corners");
  return GetValue<bool>(value_ptr);
}

MIND_API_OPERATOR_IMPL(UpsampleTrilinear3DGrad, BaseOperator);
MIND_API_OPERATOR_IMPL(UpsampleNearest3DGrad, BaseOperator);
// AG means auto generated
class MIND_API AGUpsampleInterpolating3DGradInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return UpsampleInterpolating3DGradInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return UpsampleInterpolating3DGradInferType(primitive, input_args);
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return UpsampleInterpolating3DGradInfer(engine, primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(UpsampleTrilinear3DGrad, prim::kPrimUpsampleTrilinear3DGrad,
                                 AGUpsampleInterpolating3DGradInfer, false);
REGISTER_PRIMITIVE_OP_INFER_IMPL(UpsampleNearest3DGrad, prim::kPrimUpsampleNearest3DGrad,
                                 AGUpsampleInterpolating3DGradInfer, false);
}  // namespace ops
}  // namespace mindspore
