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

#include "ops/grad/grid_sampler_2d_grad.h"
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
const size_t KZero = 0;
const size_t KOne = 1;
const size_t KTwo = 2;
const size_t KThree = 3;
const size_t KFour = 4;

abstract::TupleShapePtr GridSampler2DGradInferShape(const PrimitivePtr &primitive,
                                                    const std::vector<AbstractBasePtr> &input_args) {
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[KZero]->BuildShape())[kShape];
  auto input_x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[KOne]->BuildShape())[kShape];
  auto grid_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[KTwo]->BuildShape())[kShape];
  int64_t batch_rank = 0;
  if (primitive->HasAttr(kBatchRank)) {
    batch_rank = GetValue<int64_t>(primitive->GetAttr(kBatchRank));
  }
  // make sure the shape is {*B, N, C, H, W}, which is {batch_rank + 4} dimensions.
  int64_t grad_rank = grad_shape.size() - batch_rank;
  if (grad_rank != KFour) {
    MS_EXCEPTION(ValueError) << "Grad must be a 4-dimensional tensor, but got " << std::to_string(grad_rank)
                             << "-dimensional tensor.";
  }
  int64_t input_x_rank = input_x_shape.size() - batch_rank;
  if (input_x_rank != KFour) {
    MS_EXCEPTION(ValueError) << "Input_x must be a 4-dimensional tensor, but got " << std::to_string(input_x_rank)
                             << "-dimensional tensor.";
  }
  int64_t grid_rank = grid_shape.size() - batch_rank;
  if (grid_rank != KFour) {
    MS_EXCEPTION(ValueError) << "Grid must be a 4-dimensional tensor, but got " << std::to_string(grid_rank)
                             << "-dimensional tensor.";
  }
  // check if batch dimension shapes of `input_x`, `grid` and `grad` are the same.
  for (int64_t index = 0; index < batch_rank; index++) {
    if (input_x_shape[index] != grid_shape[index] || input_x_shape[index] != grad_shape[index]) {
      MS_EXCEPTION(ValueError) << "The batch dimension of `input_x`, `grid` and `grad` must be equal, but got "
                               << input_x_shape[index] << ", " << grid_shape[index] << " and " << grad_shape[index];
    }
  }
  if (input_x_shape[batch_rank] != grid_shape[batch_rank]) {
    MS_EXCEPTION(ValueError) << "The shape of grid is " << input_args[KTwo]->BuildShape()->ToString()
                             << " , but the shape of input_x is " << input_args[KOne]->BuildShape()->ToString()
                             << " . The first dimension of grid and input_x must be equal.";
  }
  if (grid_shape[batch_rank + KThree] != SizeToLong(KTwo)) {
    MS_EXCEPTION(ValueError) << "The last dimension of grid must be 2, but got "
                             << std::to_string(grid_shape[batch_rank + KThree]);
  }
  std::vector<int64_t> out_shape = {input_x_shape[batch_rank + KZero], input_x_shape[batch_rank + KOne],
                                    grid_shape[batch_rank + KOne], grid_shape[batch_rank + KTwo]};
  bool shape_error = false;
  for (size_t i = KZero; i < KFour; i++) {
    if (out_shape[i] != grad_shape[batch_rank + i]) {
      shape_error = true;
      break;
    }
  }
  if (shape_error) {
    MS_EXCEPTION(ValueError) << "The shape of grad, which is the same as that of output, is "
                             << input_args[KZero]->BuildShape()->ToString() << ", but the shape of output is ("
                             << std::to_string(out_shape[KZero]) << ", " << std::to_string(out_shape[KOne]) << ", "
                             << std::to_string(out_shape[KTwo]) << ", " << std::to_string(out_shape[KThree]) << ").";
  }
  abstract::ShapePtr dx_shape = std::make_shared<abstract::Shape>(input_x_shape);
  abstract::ShapePtr dgrid_shape = std::make_shared<abstract::Shape>(grid_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{dx_shape, dgrid_shape});
}

TuplePtr GridSampler2DGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::map<std::string, TypePtr> types;
  std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  TypePtr grad_type = input_args[KZero]->BuildType();
  TypePtr input_x_type = input_args[KOne]->BuildType();
  TypePtr grid_type = input_args[KTwo]->BuildType();
  (void)types.emplace("grad", grad_type);
  (void)types.emplace("input_x", input_x_type);
  (void)types.emplace("grid", grid_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, primitive->name());
  return std::make_shared<Tuple>(std::vector<TypePtr>{input_x_type, grid_type});
}
}  // namespace

MIND_API_OPERATOR_IMPL(GridSampler2DGrad, BaseOperator);
AbstractBasePtr GridSampler2DGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_types = GridSampler2DGradInferType(primitive, input_args);
  auto infer_shapes = GridSampler2DGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shapes, infer_types);
}

std::string GridSampler2DGrad::get_interpolation_mode() const {
  auto value_ptr = this->GetAttr("interpolation_mode");
  return GetValue<std::string>(value_ptr);
}

std::string GridSampler2DGrad::get_padding_mode() const {
  auto value_ptr = this->GetAttr("padding_mode");
  return GetValue<std::string>(value_ptr);
}

bool GridSampler2DGrad::get_align_corners() const {
  auto value_ptr = this->GetAttr("align_corners");
  return GetValue<bool>(value_ptr);
}

REGISTER_PRIMITIVE_EVAL_IMPL(GridSampler2DGrad, prim::kPrimGridSampler2DGrad, GridSampler2DGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
