/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/constant_of_shape.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "ops/array_ops.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "abstract/ops/primitive_infer_map.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void ConstantOfShape::Init(int64_t data_type, const std::vector<float> &value) {
  this->set_data_type(data_type);
  this->set_value(value);
}

void ConstantOfShape::set_data_type(int64_t data_type) { (void)this->AddAttr(kDataType, api::MakeValue(data_type)); }

int64_t ConstantOfShape::get_data_type() const {
  auto value_ptr = this->GetAttr(kDataType);
  return GetValue<int64_t>(value_ptr);
}

void ConstantOfShape::set_value(const std::vector<float> &value) { (void)this->AddAttr(kValue, api::MakeValue(value)); }

std::vector<float> ConstantOfShape::get_value() const {
  auto value_ptr = this->GetAttr(kValue);
  return GetValue<std::vector<float>>(value_ptr);
}

MIND_API_OPERATOR_IMPL(ConstantOfShape, BaseOperator);

namespace {
abstract::ShapePtr ConstantOfShapeInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, 1, primitive->name());
  auto input = input_args[0];
  if (!input_args[0]->isa<abstract::AbstractTensor>()) {
    MS_LOG(EXCEPTION) << "For '" << prim_name << "', the inputs[0] must be a tensor, but got: " << input->ToString()
                      << ".";
  }
  auto output_shape = GetShapeValue(primitive, input);
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr ConstantOfShapeInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto value_ptr = primitive->GetAttr(kDataType);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return TypeIdToType(static_cast<TypeId>(GetValue<int64_t>(value_ptr)));
}
}  // namespace

class MIND_API ConstantOfShapeInferBase : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return ConstantOfShapeInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return ConstantOfShapeInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(ConstantOfShape, prim::kPrimConstantOfShape, ConstantOfShapeInferBase, false);
}  // namespace ops
}  // namespace mindspore
