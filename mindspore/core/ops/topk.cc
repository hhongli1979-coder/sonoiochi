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

#include <set>
#include "ops/topk.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
void TopK::Init(const bool sorted) { this->set_sorted(sorted); }
void TopK::set_sorted(const bool sorted) { (void)this->AddAttr(kSorted, MakeValue(sorted)); }

bool TopK::get_sorted() const {
  auto value_ptr = this->GetAttr(kSorted);
  return GetValue<bool>(value_ptr);
}
namespace {
  // infer shape
  abstract::TupleShapePtr TopKInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();
    const int64_t input_num = 2;
    (void)CheckAndConvertUtils::CheckInteger("top_k_infer", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
    // auto x_shape = ;
    auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
    int64_t k_v;
    if (input_args[1]->isa<abstract::AbstractTensor>()) {
      // if k is tensor
      auto axis = input_args[1]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(axis);
      auto axis_value_ptr = axis->BuildValue();
      MS_EXCEPTION_IF_NULL(axis_value_ptr);
      auto axis_tensor = axis_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(axis_tensor);
      k_v = *static_cast<int64_t *>(axis_tensor->data_c());
    } else if (input_args[1]->isa<abstract::AbstractScalar>()) {
      auto k_value_ptr = input_args[1]->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      k_v = GetValue<int64_t>(k_value_ptr);
    } else {
      MS_LOG(EXCEPTION) << "Invalid abstract type:" << input_args[1]->type_name();
    }
    auto ndims = x_shape.size() - 1;
    x_shape[ndims] = k_v;
    
    // auto shape_element = x_shape.cast<abstract::ShapePtr>();
    // auto shape_element = abstract::BaseShapePtr(x_shape);
    auto shape_ptr = std::make_shared<abstract::Shape>(x_shape);
    // MS_EXCEPTION_IF_NULL(x_shape);
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{shape_ptr, shape_ptr});
  }

  // infer dtype
  TuplePtr TopKInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {

    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();
    const int64_t input_num = 2;
    (void)CheckAndConvertUtils::CheckInteger("top_k_infer", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
    for (const auto &item : input_args) {
      MS_EXCEPTION_IF_NULL(item);
    }
    auto output1_type = kInt32;
    const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
    auto output0_type =
      CheckAndConvertUtils::CheckTensorTypeValid("input_x", input_args[0]->BuildType(), valid_types, prim_name);
    std::vector<TypePtr> type_tuple;
    type_tuple.push_back(output0_type);
    type_tuple.push_back(output1_type);
    return std::make_shared<Tuple>(type_tuple);
  }

}
  AbstractBasePtr TopKInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  // auto prim_name = primitive->name();
  // const int64_t input_num = 2;
  // (void)CheckAndConvertUtils::CheckInteger("top_k_infer", SizeToLong(input_args.size()), kEqual, input_num, prim_name);

  // // Infer dtype
  // for (const auto &item : input_args) {
  //   MS_EXCEPTION_IF_NULL(item);
  // }
  // auto output1_type = kInt32;
  // const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  // auto output0_type =
  //   CheckAndConvertUtils::CheckTensorTypeValid("input_x", input_args[0]->BuildType(), valid_types, prim_name);

  // // Infer shape
  // auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  // auto k_v = GetValue<int>(input_args[1]->BuildValue());
  // auto ndims = x_shape.size() - 1;
  // x_shape[ndims] = k_v;

  // auto output0 = std::make_shared<abstract::AbstractTensor>(output0_type, x_shape);
  // auto output1 = std::make_shared<abstract::AbstractTensor>(output1_type, x_shape);
  // AbstractBasePtrList output = {output0, output1};
  // return std::make_shared<abstract::AbstractTuple>(output);
  auto infertype = TopKInferType(primitive, input_args);
  auto infershape = TopKInferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(TopK, prim::kPrimTopK, TopKInfer, nullptr, true);
// REGISTER_PRIMITIVE_C(kNameTopK, TopK);
}  // namespace ops
}  // namespace mindspore
