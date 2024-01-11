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

#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/image_ops.h"
#include "ops/upsample_utils.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "mindapi/base/types.h"
#include "ops/primitive_c.h"
#include "ops/upsample_interpolating_3d.h"
#include "ops/upsample_nearest_3d.h"
#include "ops/upsample_trilinear_3d.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kUpsample3DInputNum = 3;
constexpr int64_t kUpsample3DExpectedRank = 5;

abstract::ShapePtr UpsampleInterpolating3DInferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kUpsample3DInputNum, prim_name);
  for (auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  const auto &x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  if (!IsDynamicRank(x_shape)) {
    (void)CheckAndConvertUtils::CheckInteger("dimension of x", SizeToLong(x_shape.size()), kEqual,
                                             kUpsample3DExpectedRank, prim_name);
  }
  auto out_shape = InferShapeFromSizeOrScales(primitive, input_args, std::make_pair(1, 2), x_shape);

  return std::make_shared<abstract::TensorShape>(std::move(out_shape));
}

TypePtr UpsampleInterpolatingInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  std::set<TypePtr> valid_types(common_float_types);
  if (prim_name == "UpsampleNearest3D") {
    (void)valid_types.insert(kUInt8);
  }
  auto x_arg = input_args.at(kInputIndex0);
  MS_EXCEPTION_IF_NULL(x_arg);
  auto x_type = x_arg->GetType();
  return CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
}
}  // namespace

abstract::AbstractBasePtr UpsampleInterpolating3DInfer(const abstract::AnalysisEnginePtr &,
                                                       const PrimitivePtr &primitive,
                                                       const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kUpsample3DMaxInputNum, prim_name);
  auto type = UpsampleInterpolatingInferType(primitive, input_args);
  auto shape = UpsampleInterpolating3DInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}

bool UpsampleTrilinear3D::get_align_corners() const {
  auto value_ptr = this->GetAttr("align_corners");
  return GetValue<bool>(value_ptr);
}

MIND_API_OPERATOR_IMPL(UpsampleNearest3D, BaseOperator);
MIND_API_OPERATOR_IMPL(UpsampleTrilinear3D, BaseOperator);

// AG means auto generated
class MIND_API AGUpsampleInterpolating3DInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return UpsampleInterpolating3DInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return UpsampleInterpolatingInferType(primitive, input_args);
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return UpsampleInterpolating3DInfer(engine, primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(UpsampleTrilinear3D, prim::kPrimUpsampleTrilinear3D, AGUpsampleInterpolating3DInfer,
                                 false);
REGISTER_PRIMITIVE_OP_INFER_IMPL(UpsampleNearest3D, prim::kPrimUpsampleNearest3D, AGUpsampleInterpolating3DInfer,
                                 false);
}  // namespace ops
}  // namespace mindspore
