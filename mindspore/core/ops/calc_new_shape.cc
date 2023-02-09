/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/calc_new_shape.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
void CalcNewShape::Init(const int64_t position) { set_position(position); }
void CalcNewShape::set_position(const int64_t position) { (void)AddAttr(kPosition, api::MakeValue(position)); }
int64_t CalcNewShape::get_position() const { return GetValue<int64_t>(GetAttr(kPosition)); }

MIND_API_OPERATOR_IMPL(CalcNewShape, BaseOperator);

abstract::BaseShapePtr CalcNewShapeInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto shape_of_shape = input_args[0]->BuildShape();
  abstract::BaseShapePtrList new_shape_shapes;
  (void)new_shape_shapes.push_back(abstract::kNoShape);
  (void)new_shape_shapes.push_back(abstract::kNoShape);
  auto shape_of_new_shape = std::make_shared<abstract::TupleShape>(new_shape_shapes);
  
  auto num_of_free_dims = shape_of_shape->cast<abstract::TupleShapePtr>()->size() - 2;

  abstract::BaseShapePtrList free_dims_shape_list;
  for (size_t i = 0; i < num_of_free_dims; i++) {
    (void)free_dims_shape_list.push_back(abstract::kNoShape);
  }
  auto shape_of_free_dims = std::make_shared<abstract::TupleShape>(free_dims_shape_list);

  abstract::BaseShapePtrList out_shapes;
  (void)out_shapes.push_back(shape_of_new_shape);
  (void)out_shapes.push_back(shape_of_shape);
  (void)out_shapes.push_back(shape_of_free_dims);

  return std::make_shared<abstract::TupleShape>(out_shapes);
}

TypePtr CalcNewShapeInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto shape_of_shape = input_args[0]->BuildShape();
  auto num_of_free_dims = shape_of_shape->cast<abstract::TupleShapePtr>()->size() - 2;

  TypePtrList free_dims_type_list;
  for (size_t i = 0; i < num_of_free_dims; i++) {
    (void)free_dims_type_list.push_back(kInt64);
  }
  TypePtrList new_shape_type_list;
  (void)new_shape_type_list.push_back(kInt64);
  (void)new_shape_type_list.push_back(kInt64);
  auto new_shape_type = std::make_shared<Tuple>(new_shape_type_list);
  auto transpose_perm_type = input_args[0]->BuildType();
  auto free_dims_type = std::make_shared<Tuple>(free_dims_type_list);

  TypePtrList out_types;
  (void)out_types.emplace_back(new_shape_type);
  (void)out_types.emplace_back(transpose_perm_type);
  (void)out_types.emplace_back(free_dims_type);
  return std::make_shared<Tuple>(out_types);
}

class MIND_API CalcNewShapeInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return CalcNewShapeInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return CalcNewShapeInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(CalcNewShape, prim::kPrimCalcNewShape, CalcNewShapeInfer, false);
}  // namespace ops
}  // namespace mindspore
