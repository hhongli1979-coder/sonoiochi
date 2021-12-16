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
#include "ops/scatter_nd.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ScatterNdInferShape(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
 auto prim_name = prim->name();
 auto shape_value = input_args[kInputIndex2]->BuildValue();
 (void)CheckAndConvertUtils::CheckTupleInt("shpae valueptr", shape_value, prim_name);
 auto shape_value_element = GetValue<std::vector<int64_t>>(shape_value);
 for (const auto &shape : shape_value_element) {
   (void)CheckAndConvertUtils::CheckInteger("shape value", shape, kGreaterThan, 0, prim_name);
 }
 auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
 auto update_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
 auto indices_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
 auto update_shape_ptr = input_args[kInputIndex1]->BuildShape()->cast<abstract::ShapePtr>();
 if (indices_shape_ptr->IsDynamic() || update_shape_ptr->IsDynamic()) {
   ShapeVector out_min_shape = {};
   ShapeVector out_max_shape = {};
   for (size_t i = 0; i < shape_value_element.size(); i++) {
     out_min_shape.push_back(1);
     out_max_shape.push_back(shape_value_element[i]);
   }
   return std::make_shared<abstract::Shape>(shape_value_element, out_min_shape, out_max_shape);
 }
 (void)CheckAndConvertUtils::CheckInteger("indices_shape[0] and update_shape[0]", indices_shape[0], kEqual,
                                          update_shape[0], prim_name);
 return std::make_shared<abstract::Shape>(shape_value_element);
}

TypePtr ScatterNdInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
 auto prim_name = prim->name();
 const std::set<TypePtr> indices_valid_types = {kInt32, kInt64};
 const std::set<TypePtr> update_valid_types = {kTensorType};
 const std::set<TypePtr> shape_valid_types = {kTuple};
 auto indices_type = input_args[kInputIndex0]->BuildType();
 auto update_type = input_args[kInputIndex1]->BuildType();
 auto shape_type = input_args[kInputIndex2]->BuildType();
 (void)CheckAndConvertUtils::CheckTypeValid("update type", update_type, update_valid_types, prim_name);
 (void)CheckAndConvertUtils::CheckTensorTypeValid("indices type", indices_type, indices_valid_types, prim_name);
 (void)CheckAndConvertUtils::CheckTypeValid("shape type", shape_type, shape_valid_types, prim_name);
 return update_type;
}
}  // namespace

AbstractBasePtr ScatterNdInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
 MS_EXCEPTION_IF_NULL(primitive);
 const int64_t kInputNum = 3;
 (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, kInputNum,
                                          primitive->name());
 for (const auto &item : input_args) {
   MS_EXCEPTION_IF_NULL(item);
 }
 auto infer_type = ScatterNdInferType(primitive, input_args);
 auto infer_shape = ScatterNdInferShape(primitive, input_args);
 return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(ScatterNd, prim::kPrimScatterNd, ScatterNdInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
