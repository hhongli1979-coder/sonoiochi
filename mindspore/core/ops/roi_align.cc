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

#include "ops/roi_align.h"

#include <map>
#include <set>
#include <string>
#include <vector>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ROIAlignInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto features_shape_ptr = input_args[0]->BuildShape();
  MS_EXCEPTION_IF_NULL(features_shape_ptr);
  auto rois_shape_ptr = input_args[1]->BuildShape();
  MS_EXCEPTION_IF_NULL(rois_shape_ptr);
  auto features_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(features_shape_ptr);
  auto rois_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(rois_shape_ptr);
  auto features_shape = features_shape_map[kShape];
  auto rois_shape = rois_shape_map[kShape];
  const int64_t kFeaturesDim = 4;
  (void)CheckAndConvertUtils::CheckInteger("features dim", SizeToLong(features_shape.size()), kLessEqual, kFeaturesDim,
                                           primitive->name());
  auto pooled_height_ptr = primitive->GetAttr("pooled_height");
  MS_EXCEPTION_IF_NULL(pooled_height_ptr);
  auto pooled_width_ptr = primitive->GetAttr("pooled_width");
  MS_EXCEPTION_IF_NULL(pooled_width_ptr);
  auto pooled_height = GetValue<int64_t>(pooled_height_ptr);
  auto pooled_width = GetValue<int64_t>(pooled_width_ptr);
  ShapeVector ret_shape{rois_shape[0], features_shape[1], pooled_height, pooled_width};
  ShapeVector ret_min_shape{rois_shape[0], features_shape[1], pooled_height, pooled_width};
  ShapeVector ret_max_shape{rois_shape[0], features_shape[1], pooled_height, pooled_width};
  if (features_shape_ptr->IsDynamic()) {
    ret_min_shape[1] = features_shape_map[kMinShape][1];
    ret_max_shape[1] = features_shape_map[kMaxShape][1];
  }
  return std::make_shared<abstract::Shape>(ret_shape, ret_min_shape, ret_max_shape);
}

TypePtr ROIAlignInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto features_type = input_args[0]->BuildType();
  auto rois_type = input_args[1]->BuildType();
  std::set<TypePtr> check_list = {kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("features_type", features_type, check_list, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("rois_type", rois_type, check_list, primitive->name());
  return features_type;
}
}  // namespace
AbstractBasePtr ROIAlignInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto infer_type = ROIAlignInferType(primitive, input_args);
  auto infer_shape = ROIAlignInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ROIAlign, prim::kPrimROIAlign, ROIAlignInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
