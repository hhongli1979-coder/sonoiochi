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

#include "ops/histogram_fixed_width.h"
#include "mindapi/ir/type.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
void HistogramFixedWidth::set_nbins(const int32_t nbins) { (void)this->AddAttr(kNbins, api::MakeValue(nbins)); }
void HistogramFixedWidth::set_dtype(const TypeId dtype) { (void)this->AddAttr(kDType, api::Type::GetType(dtype)); }

int32_t HistogramFixedWidth::get_nbins() const {
  return static_cast<int32_t>(GetValue<int64_t>(GetAttr(kNbins)));  
}

TypeId HistogramFixedWidth::get_dtype() const {
  return GetAttr(kDType)->cast<api::TensorTypePtr>()->element()->type_id();
}

void HistogramFixedWidth::Init(const int32_t nbins,const TypeId dtype) {
  auto op_name = this->name();
  if (nbins<1) {
    MS_LOG(ERROR) << "nbins cannot be less than 1 ";}
  this->set_nbins(nbins);
  this->set_dtype(dtype);
}

namespace {
abstract::ShapePtr HistogramFixedWidthInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  int32_t nbins = GetValue<int64_t>(primitive->GetAttr(kNbins));
  if (nbins<1) {
    MS_LOG(ERROR) << "nbins cannot be less than 1 ";}
  ShapeVector out_shape = std::vector<int64_t>(1,nbins);
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr HistogramFixedWidthInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
  MS_LOG(EXCEPTION) << "For '" << prim->name()
                    << ", the input args used for infer shape and type is necessary, but missing it.";
}
  const std::set<TypePtr> valid_types = {kInt32, kFloat16, kFloat32};
  CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("range", input_args[1]->BuildType(), valid_types, prim->name());
  TypePtr y_dtype = kInt32;
  return y_dtype;
}
}  // namespace


AbstractBasePtr HistogramFixedWidthInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputsNum, primitive->name());
  auto infer_type = HistogramFixedWidthInferType(primitive, input_args);
  auto infer_shape = HistogramFixedWidthInferShape(primitive, input_args);                
  return abstract::MakeAbstract(infer_shape, infer_type);
}

MIND_API_OPERATOR_IMPL(HistogramFixedWidth, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(HistogramFixedWidth, prim::kPrimHistogramFixedWidth, HistogramFixedWidthInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
