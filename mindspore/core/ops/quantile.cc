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
#include "ops/quantile.h"

#include <set>
#include <map>
#include <string>
#include <vector>
#include <iostream>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr QuantileInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto input = input_args[0]->BuildShape();
  MS_EXCEPTION_IF_NULL(input);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto q_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];

  std::vector<int64_t> out_shape;
  auto dim_ptr = primitive->GetAttr("dim");
  MS_EXCEPTION_IF_NULL(dim_ptr);

  auto dim = GetValue<int64_t>(dim_ptr);
  int64_t input_dim = input_shape.size();
  int wrapped_input_dim = input_dim;

  if (wrapped_input_dim <= 0) {
    wrapped_input_dim = 1;
  }

  if (dim != kQuantileDefaultDim && (dim < -wrapped_input_dim || dim >= wrapped_input_dim)) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the attr dim must be range of [" << -wrapped_input_dim
                             << "," << (wrapped_input_dim - 1) << "]";
  }

  if (dim < 0) {
    dim = dim + wrapped_input_dim;
  }
  auto keep_dims_ptr = primitive->GetAttr("keep_dims");
  MS_EXCEPTION_IF_NULL(keep_dims_ptr);
  auto keep_dims = GetValue<bool>(keep_dims_ptr);
  int q_size = 1;
  for (uint64_t i = 0; i < q_shape.size(); i++) {
    q_size *= q_shape[i];
  }
  auto q_dim = q_shape.size();
  if (dim != kQuantileDefaultDim && input_dim > 0) {
    out_shape = input_shape;
    if (keep_dims) {
      out_shape[dim] = 1;
    } else {
      out_shape.erase(out_shape.begin() + dim);
    }
  } else if (keep_dims) {
    out_shape = std::vector<int64_t>(input_dim, 1);
  }
  if (q_dim > 0) {
    out_shape.insert(out_shape.begin(), q_size);
  }

  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr QuantileInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  auto q_type = input_args[1]->BuildType();
  MS_EXCEPTION_IF_NULL(q_type);
  auto prim_name = primitive->name();

  if (!(input_type->isa<TensorType>())) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", the input must be a Tensor, but got " << input_type->ToString()
                            << ".";
  }
  if (!(q_type->isa<TensorType>())) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", the input q must be a Tensor, but got " << q_type->ToString()
                            << ".";
  }
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};

  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", input_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("q", q_type, valid_types, prim_name);
  return input_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(Quantile, BaseOperator);

void Quantile::Init(int64_t dim, bool keepdim) {
  set_dim(dim);
  set_keepdim(keepdim);
}

void Quantile::set_dim(int64_t dim) { (void)AddAttr(kDim, api::MakeValue(dim)); }

void Quantile::set_keepdim(bool keepdim) { (void)AddAttr(kKeepdim, api::MakeValue(keepdim)); }

int64_t Quantile::get_dim() const {
  auto value_ptr = GetAttr(kDim);
  return GetValue<int64_t>(value_ptr);
}

bool Quantile::get_keepdim() const {
  auto value_ptr = GetAttr(kKeepdim);
  return GetValue<bool>(value_ptr);
}

AbstractBasePtr QuantileInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = QuantileInferType(primitive, input_args);
  auto infer_shape = QuantileInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Quantile, prim::kPrimQuantile, QuantileInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
