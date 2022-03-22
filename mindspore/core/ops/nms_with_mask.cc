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

#include "ops/nms_with_mask.h"

#include <algorithm>
#include <set>

#include "ops/op_utils.h"
#include "abstract/primitive_infer_map.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr NMSWithMaskInferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 1;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto bboxes_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  MS_LOG(ERROR) << "bboxes_shape:" << bboxes_shape;
  MS_LOG(ERROR) << "bboxes_shape_kshape:" << bboxes_shape[kShape];
  // bboxes rank must be equal with 2
  (void)CheckAndConvertUtils::CheckInteger("bboxes_shape rank", bboxes_shape[kShape].size(), kEqual, 2, prim_name);
  // bboxes shape[1] must be equal with 5
  (void)CheckAndConvertUtils::CheckInteger("bboxes_shapep[1]", bboxes_shape[kShape][1], kEqual, 5, prim_name);
  ShapeVector select_idx_shape = {bboxes_shape[kShape][0]};
  auto bboxes_shape_ptr = input_args[kInputIndex0]->BuildShape();
  MS_LOG(ERROR) << "debug:1";
  if (bboxes_shape_ptr->IsDynamic()) {
    ShapeVector select_idx_min_shape = {bboxes_shape[kMinShape][0]};
    ShapeVector select_idx_max_shape = {bboxes_shape[kMaxShape][0]};
    auto select_idx_shape_ptr =
      std::make_shared<abstract::Shape>(select_idx_shape, select_idx_min_shape, select_idx_max_shape);
    return std::make_shared<abstract::TupleShape>(
      std::vector<abstract::BaseShapePtr>{bboxes_shape_ptr, select_idx_shape_ptr, select_idx_shape_ptr});
  }
  MS_LOG(ERROR) << "debug:2";
  // bboxes shape[0] must be positive
  (void)CheckAndConvertUtils::CheckInteger("bboxes_shape[0]", bboxes_shape[kShape][0], kGreaterEqual, 0, prim_name);
  auto select_idx_shape_ptr = std::make_shared<abstract::Shape>(select_idx_shape);
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{bboxes_shape_ptr, select_idx_shape_ptr, select_idx_shape_ptr});
}

TuplePtr NMSWithMaskInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 1;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto bboxes_type_ptr = input_args[kInputIndex0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  // bboxes type must be valid
  (void)CheckAndConvertUtils::CheckTensorTypeValid("bboxes_dtype", bboxes_type_ptr, valid_types, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{bboxes_type_ptr, kInt32, kBool});
}
}  // namespace

AbstractBasePtr NMSWithMaskInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto infer_shape = NMSWithMaskInferShape(primitive, input_args);
  auto infer_type = NMSWithMaskInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(NMSWithMask, prim::kPrimNMSWithMask, NMSWithMaskInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
