/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "ops/affine_grid.h"
#include <memory>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
// afine_grid
abstract::ShapePtr AffineGridInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  // auto x_input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  // std::vector<int64_t> y_shape = {x_input_shape[0], x_input_shape[1], 3 * 3};
  // MS_LOG(ERROR) << "y_shape  = " << y_shape;
  auto x_input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  std::vector<int64_t> y_shape = {x_input_shape[0], x_input_shape[1], x_input_shape[2]}; //1,2,3
  MS_LOG(ERROR) << "y_shape = " << y_shape;
  auto shape_value = input_args[1]->BuildValue();
  MS_LOG(ERROR) << "shape_value = " << shape_value;

  

  auto keep_prop = input_args[1];
  MS_EXCEPTION_IF_NULL(keep_prop);
  auto keep_prop_value = keep_prop->BuildValue();
  MS_EXCEPTION_IF_NULL(keep_prop_value);
  if (keep_prop->isa<abstract::AbstractTensor>()) {
    MS_LOG(ERROR) << "Tensor 0000000000000 ";

  }
  auto axis = input_args[1]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(axis);
  auto axis_value_ptr = axis->BuildValue();
  MS_EXCEPTION_IF_NULL(axis_value_ptr);
  auto min_value = input_args[1]->cast<abstract::AbstractTensorPtr>()->get_max_value();
  MS_LOG(ERROR) << "min_value =  " << min_value;

  auto axis_tensor = input_args[1]->cast<abstract::AbstractTensorPtr>();
  auto axis_shape = axis_tensor->shape()->shape();
  auto axis_tensor_value = axis_tensor->element();

  MS_LOG(ERROR) << "axis_shape =  " << axis_shape.size();  //1
  MS_LOG(ERROR) << "axis_shape[0] =  " << axis_shape[0];   //4
  MS_LOG(ERROR) << "axis_shape[1] =  " << axis_tensor->element();   //AbstractScalar(Type: Int32, Value: AnyValue, Shape: NoShape)

  if (axis_value_ptr->isa<tensor::Tensor>()) {
    MS_LOG(ERROR) << "Tensor 1111111111 ";
  } else if (axis_value_ptr->isa<abstract::AbstractScalar>()) {
    MS_LOG(ERROR) << "Tensor 22222222222 ";
  } else if(input_args[1]->isa<abstract::AbstractTuple>()){
    MS_LOG(ERROR) << "Tensor 33333333333 ";
  } else if(input_args[1]->isa<abstract::AbstractList>()){
    MS_LOG(ERROR) << "Tensor 44444444444 ";
  } else if(keep_prop_value->isa<tensor::Tensor>()){
    MS_LOG(ERROR) << "Tensor 55555555555555 ";
  } else if (keep_prop->isa<abstract::AbstractScalar>()){
    MS_LOG(ERROR) << "Tensor 666666666666666 ";
  }
  MS_LOG(ERROR) << "Tensor !!!!!!!!!!!! ";

  MS_LOG(ERROR) << "Tensor end end end  ";
  // MS_LOG(ERROR) << "string_num = " << *string_num;
  // auto elements = input_args[1]->isa<abstract::AbstractTuple>()
  //                   ? input_args[1]->cast<abstract::AbstractTuplePtr>()->elements()
  //                   : input_args[1]->cast<abstract::AbstractListPtr>()->elements();
  // MS_LOG(ERROR) << "elements = " << elements;
  // auto shape_0 = elements[0]->BuildShape();
  // MS_LOG(ERROR) << "shape_0 = " << shape_0;
  // auto element0_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(shape_0);
  std::vector<int64_t> state_shape = {x_input_shape[0], 24, 24, x_input_shape[2]};
  return std::make_shared<abstract::Shape>(state_shape);
}

TypePtr AffineGridInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  // return kFloat32;
  const std::string op_name = prim->name();
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32}; 
  return CheckAndConvertUtils::CheckTensorTypeValid("input_type", input_type, valid_types, op_name);
}


AbstractBasePtr AffineGridInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = AffineGridInferType(primitive, input_args);
  MS_LOG(ERROR) << "infer_type = " << infer_type;
  auto infer_shape = AffineGridInferShape(primitive, input_args);
  MS_LOG(ERROR) << "end!!!!!!!!!!!!!!!!!![";
  return abstract::MakeAbstract(infer_shape, infer_type);

}
REGISTER_PRIMITIVE_EVAL_IMPL(AffineGrid, prim::kPrimAffineGrid, AffineGridInfer, nullptr, false);
}  // namespace ops
}  // namespace mindspore