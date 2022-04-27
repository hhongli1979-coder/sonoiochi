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
#include "ops/grad/grid_sampler_2d_grad.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
const size_t kZero2D = 0;
const size_t kOne2D = 1;
const size_t kTwo2D = 2;
const size_t kThree2D = 3;
const size_t kFour2D = 4;

abstract::TupleShapePtr GridSampler2DGradInferShape(const PrimitivePtr &primitive,
                                                    const std::vector<AbstractBasePtr> &input_args) {
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kZero2D]->BuildShape())[kShape];
  auto input_x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kOne2D]->BuildShape())[kShape];
  auto grid_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kTwo2D]->BuildShape())[kShape];
  if (grad_shape.size() != kFour2D) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', Grad must be a 4-dimensional tensor, but got "
                             << std::to_string(grad_shape.size()) << "-dimensional tensor.";
  }
  if (input_x_shape.size() != kFour2D) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', Input_x must be a 4-dimensional tensor, but got "
                             << std::to_string(input_x_shape.size()) << "-dimensional tensor.";
  }
  if (grid_shape.size() != kFour2D) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', Grid must be a 4-dimensional tensor, but got "
                             << std::to_string(grid_shape.size()) << "-dimensional tensor.";
  }
  if (input_x_shape[kZero2D] != grid_shape[kZero2D]) {
    MS_EXCEPTION(ValueError)
      << "For '" << primitive->name()
      << "', the first dimension of 'grid' and 'input_x' must be equal. but got the shape of 'grid' is "
      << input_args[kTwo2D]->BuildShape()->ToString() << ", the shape of 'input_x' is "
      << input_args[kOne2D]->BuildShape()->ToString() << ".";
  }
  if (grid_shape[kThree2D] != kTwo2D) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', The last dimension of grid must be 2, but got "
                             << std::to_string(grid_shape[kFour2D]);
  }
  std::vector<int64_t> out_shape = {input_x_shape[kZero2D], input_x_shape[kOne2D], grid_shape[kOne2D],
                                    grid_shape[kTwo2D], grid_shape[kThree2D]};
  bool shape_error = false;
  for (size_t i = kZero2D; i < kFour2D; i++) {
    if (out_shape[i] != grad_shape[i]) {
      shape_error = true;
      break;
    }
  }
  if (shape_error) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', The shape of grad, which is the same as that of output, is "
                             << input_args[kZero2D]->BuildShape()->ToString() << ", but the shape of output is ("
                             << std::to_string(out_shape[kZero2D]) << ", " << std::to_string(out_shape[kOne2D]) << ", "
                             << std::to_string(out_shape[kTwo2D]) << ", " << std::to_string(out_shape[kThree2D])
                             << ").";
  }
  abstract::ShapePtr dx_shape = std::make_shared<abstract::Shape>(input_x_shape);
  abstract::ShapePtr dgrid_shape = std::make_shared<abstract::Shape>(grid_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{dx_shape, dgrid_shape});
}

TuplePtr GridSampler2DGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::map<std::string, TypePtr> types;
  std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  TypePtr grad_type = input_args[kZero2D]->BuildType();
  TypePtr input_x_type = input_args[kOne2D]->BuildType();
  TypePtr grid_type = input_args[kTwo2D]->BuildType();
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
  const int64_t input_num = kThree2D;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_types = GridSampler2DGradInferType(primitive, input_args);
  auto infer_shapes = GridSampler2DGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shapes, infer_types);
}

REGISTER_PRIMITIVE_EVAL_IMPL(GridSampler2DGrad, prim::kPrimGridSampler2DGrad, GridSampler2DGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
