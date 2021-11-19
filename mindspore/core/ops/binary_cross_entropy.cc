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

#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <map>

#include "ops/binary_cross_entropy.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr BinaryCrossEntroyInferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
  
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 3;
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  
  MS_LOG(ERROR) << "1" ;

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto y_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto weight_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  CheckAndConvertUtils::Check("x shape", x_shape, kEqual, "y shape", y_shape, prim_name, ValueError);
  
  MS_LOG(ERROR) << "2" ;

  if (weight_shape.size()>0) {
    CheckAndConvertUtils::Check("y shape", y_shape, kEqual, "weight shape", weight_shape, prim_name, ValueError);
  }

  MS_LOG(ERROR) << "3" ;

  auto out_shape = x_shape;
  int64_t reduction;
  CheckAndConvertUtils::GetReductionEnumValue(primitive->GetAttr(kReduction), &reduction);
  if (reduction == REDUCTION_SUM || reduction == MEAN) {
    out_shape.resize(0);
  }
  
  //auto reduction = GetValue<int64_t>(m);
  //if (reduction == 0 || reduction == 1) {
  //  return std::make_shared<abstract::Shape>();
  //}
  
  MS_LOG(ERROR) << "4" ;

  //auto output_shape1 = input_args[kInputIndex0]->BuildShape();
  //MS_EXCEPTION_IF_NULL(output_shape1);
  //auto output_shape = output_shape1->cast<abstract::ShapePtr>();

  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr BinaryCrossEntroyInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  const int64_t kInputNum = 3;
  auto prim_name = prim->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);

  MS_LOG(ERROR) << "5" ;

  std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  std::map<std::string, TypePtr> types1,types2;
  types1.emplace("x", input_args[0]->BuildType());
  types1.emplace("y", input_args[1]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types1, valid_types, prim_name);
  
  MS_LOG(ERROR) << "6" ;

  if (input_args[2]->BuildType() != nullptr) {
    types2.emplace("x", input_args[0]->BuildType());
    types2.emplace("weight", input_args[2]->BuildType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(types2, valid_types, prim_name);
  }
  return input_args[0]->BuildType();
}
}  // namespace
/*
void BinaryCrossEntropy::set_reduction(const Reduction &reduction) {
  int64_t swi = reduction;
  (void)this->AddAttr(kReduction, MakeValue(swi));
}

Reduction BinaryCrossEntropy::get_reduction() const {
  auto value_ptr = GetAttr(kReduction);
  return Reduction(GetValue<int64_t>(value_ptr));
}
void BinaryCrossEntropy::Init(const Reduction &reduction) { this->set_reduction(reduction); }
*/
AbstractBasePtr BinaryCrossEntropyInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = BinaryCrossEntroyInferType(primitive, input_args);
  auto infer_shape = BinaryCrossEntroyInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(BinaryCrossEntropy, prim::kPrimBinaryCrossEntropy, BinaryCrossEntropyInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
