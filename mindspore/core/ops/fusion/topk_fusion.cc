/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "ops/fusion/topk_fusion.h"

#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/base_operator.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "ops/op_utils.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(TopKFusion, TopK);
void TopKFusion::Init(const bool sorted, const int64_t axis, const int64_t largest) {
  this->set_axis(axis);
  this->set_largest(largest);
  this->set_sorted(sorted);
}

void TopKFusion::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, api::MakeValue(axis)); }

void TopKFusion::set_largest(const int64_t largest) { (void)this->AddAttr(kLargest, api::MakeValue(largest)); }

int64_t TopKFusion::get_axis() const {
  auto value_ptr = GetAttr(kAxis);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

int64_t TopKFusion::get_largest() const {
  auto value_ptr = GetAttr(kLargest);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

namespace {
abstract::TupleShapePtr TopKFusionInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  auto x_shape = shape_map[kShape];
  auto input1_value = input_args[kInputIndex1]->BuildValue();
  if ((IsDynamicRank(x_shape)) || !IsValueKnown(input1_value)) {
    auto unknown_shape_p = std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
    return std::make_shared<abstract::TupleShape>(
      std::vector<abstract::BaseShapePtr>{unknown_shape_p, unknown_shape_p});
  }

  int64_t k_v = 0;
  // 2rd input is a Tensor when TopK is a dynamic shape operator
  if (input_args[kInputIndex1]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION_IF_NULL(input1_value);
    if (input1_value->isa<tensor::Tensor>()) {
      auto k_tensor_ptr = input1_value->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor_ptr);
      k_v = *static_cast<int32_t *>(k_tensor_ptr->data_c());
    }
  } else if (input_args[kInputIndex1]->isa<abstract::AbstractScalar>()) {
    k_v = GetValue<int64_t>(input1_value);
  } else {
    MS_LOG(EXCEPTION) << "Invalid abstract type:" << input_args[kInputIndex1]->type_name();
  }

  auto axis = GetValue<int64_t>(primitive->GetAttr(kAxis));
  if (axis < -1 * SizeToLong(x_shape.size()) || axis >= SizeToLong(x_shape.size())) {
    MS_LOG(EXCEPTION) << "Invalid axis: " << axis << " for op " << primitive->name();
  }
  if (axis < 0) {
    axis += SizeToLong(x_shape.size());
  }

  if (!x_shape.empty()) {
    if (x_shape[axis] != abstract::Shape::kShapeDimAny) {
      std::pair<int64_t, int64_t> k_range(0, x_shape[axis]);
      CheckAndConvertUtils::CheckInRange<int64_t>("k", k_v, kIncludeRight, k_range, prim_name);
      x_shape[axis] = k_v;
    }
  }
  auto out_shape_ptr = std::make_shared<abstract::Shape>(x_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out_shape_ptr, out_shape_ptr});
}

TuplePtr TopKFusionInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto input_type = input_args[kInputIndex0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x", input_type, valid_types, prim_name);
  auto k_type = input_args[kInputIndex1]->BuildType();
  const std::set<TypePtr> int_types = {kInt32};
  (void)CheckAndConvertUtils::CheckTypeValid("k", k_type, int_types, prim_name);
  auto output1_type = kInt32;
  return std::make_shared<Tuple>(std::vector<TypePtr>{input_type, output1_type});
}
}  // namespace

class MIND_API TopKFusionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return TopKFusionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return TopKFusionInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(TopKFusion, prim::kPrimTopKFusion, TopKFusionInfer, false);
}  // namespace ops
}  // namespace mindspore
