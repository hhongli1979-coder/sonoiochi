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
#include "ops/grad/roi_align_grad.h"

#include <vector>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ROIAlignGradInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto xdiff_shape_ptr = primitive->GetAttr("xdiff_shape");
  MS_EXCEPTION_IF_NULL(xdiff_shape_ptr);
  auto ret_shape = GetValue<ShapeVector>(xdiff_shape_ptr);
  return std::make_shared<abstract::Shape>(ret_shape, ret_shape, ret_shape);
}

TypePtr ROIAlignGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto ydiff_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(ydiff_type);
  return ydiff_type;
}
}  // namespace

AbstractBasePtr ROIAlignGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto type = ROIAlignGradInferType(primitive, input_args);
  auto shape = ROIAlignGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ROIAlignGrad, prim::kPrimROIAlignGrad, ROIAlignGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
