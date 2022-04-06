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

#include "ops/segment_mean.h"
#include <algorithm>
#include <set>
#include "ops/op_utils.h"
#include "abstract/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr SegmentMeanInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
    auto x_shape_ptr = input_args[0]->BuildShape();
    auto segment_ids_shape_ptr = input_args[1]->BuildShape();
    auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr)[kShape];
    auto segment_ids_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(segment_ids_shape_ptr)[kShape];
    ShapeVector out_shape(x_shape);
    if (x_shape_ptr->IsDynamic() || segment_ids_shape_ptr->IsDynamic()) {
        auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr);
        ShapeVector min_shape = shape_map[kMinShape];
        ShapeVector max_shape = shape_map[kMaxShape];
        out_shape[0] = abstract::Shape::SHP_ANY;
        MS_LOG(WARNING)
            << "The maximum value in segment_ids must be less than the first dimension of the max shape of input_x";
        return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
    }
    if (x_shape.size() == 0) {
        MS_EXCEPTION(ValueError) << "The rank of input_x must not be less than 1, but got 0.";
    }
    if (segment_ids_shape.size() != 1) {
        MS_EXCEPTION(ValueError) << "Segment_ids must be a 1D tensor, but got " << segment_ids_shape.size() << "D tensor";
    }
    if (segment_ids_shape[0] != x_shape[0]) {
        MS_EXCEPTION(ValueError)
            << "The amount of data for segment_ids must be equal to the first dimension of the shape of input_x, but got "
            << segment_ids_shape[0] << " and " << x_shape[0] << ".";
    }
    auto segment_ids = input_args[1]->BuildValue();
    MS_EXCEPTION_IF_NULL(segment_ids);
    if (!segment_ids->isa<AnyValue>() && !segment_ids->isa<None>()) {
        auto segment_ids_tensor = segment_ids->cast<tensor::TensorPtr>();
        MS_EXCEPTION_IF_NULL(segment_ids_tensor);
        auto data_size = segment_ids_tensor->DataSize();
        auto segment_ids_type_id = segment_ids_tensor->data_type();
        if (segment_ids_type_id == kNumberTypeInt64) {
            int64_t *segment_ids_data = reinterpret_cast<int64_t *>(segment_ids_tensor->data_c());
            out_shape[0] = static_cast<size_t>((*std::max_element(segment_ids_data, segment_ids_data + data_size)) + 1);
        } else if (segment_ids_type_id == kNumberTypeInt32) {
            int32_t *segment_ids_data = reinterpret_cast<int32_t *>(segment_ids_tensor->data_c());
            out_shape[0] = static_cast<size_t>((*std::max_element(segment_ids_data, segment_ids_data + data_size)) + 1);
        }
        return std::make_shared<abstract::Shape>(out_shape);
    }
    const size_t EXPAND_MAX = 10;
    ShapeVector min_shape(x_shape);
    ShapeVector max_shape(x_shape);
    out_shape[0] = abstract::Shape::SHP_ANY;
    min_shape[0] = 1;
    max_shape[0] = x_shape[0] * EXPAND_MAX;
    MS_LOG(WARNING)
        << "The maximum value in segment_ids cannot exceed 10 times the first dimension of the shape of input_x";
    return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
}

TypePtr SegmentMeanInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
    auto prim_name = primitive->name();
    TypePtr x_type = input_args[0]->BuildType();
    TypePtr segment_ids_type = input_args[1]->BuildType();
    const std::set<TypePtr> x_valid_types = {kFloat16, kFloat32, kFloat64, kInt8, kInt16, kComplex128, kInt32,
                                             kInt64, kUInt8, kUInt16, kUInt32, kUInt64, kComplex64};
    const std::set<TypePtr> segment_ids_valid_types = {kInt32, kInt64};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("x_type", x_type, x_valid_types, prim_name);
    (void)CheckAndConvertUtils::CheckTensorTypeValid("segment_ids_type", segment_ids_type, segment_ids_valid_types,
                                                     prim_name);
    return x_type;
}
} // namespace

MIND_API_BASE_IMPL(SegmentMean, PrimitiveC, BaseOperator);
AbstractBasePtr SegmentMeanInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
    for (const auto &item : input_args) {
        MS_EXCEPTION_IF_NULL(item);
    }
    const int64_t input_num = 2;
    CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
    auto type = SegmentMeanInferType(primitive, input_args);
    auto shape = SegmentMeanInferShape(primitive, input_args);
    return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SegmentMean, prim::kPrimSegmentMean, SegmentMeanInfer, nullptr, true);
}
} // namespace mindspore::ops
