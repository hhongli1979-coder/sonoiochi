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

#include "ops/grad/avg_pool_grad.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
// AbstractBasePtr AvgPoolGradInferOld(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
//                                     const std::vector<AbstractBasePtr> &input_args) {
//   MS_EXCEPTION_IF_NULL(primitive);
//   MS_EXCEPTION_IF_NULL(input_args[0]->BuildValue());
//   auto origin_input_shape = GetValue<std::vector<int64_t>>(input_args[0]->BuildValue());
//   auto tensor_type = input_args[1]->BuildType()->cast<TensorTypePtr>();
//   MS_EXCEPTION_IF_NULL(tensor_type);
//   auto element = tensor_type->element();
//   return std::make_shared<abstract::AbstractTensor>(element, origin_input_shape);
// }

abstract::ShapePtr AvgPoolGradInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto orig_input_shape = input_args[0]->BuildValue();
  auto orig_input_shape_tensor = orig_input_shape->cast<tensor::TensorPtr>();
  auto orig_input_shape_tensor_data_ptr = orig_input_shape_tensor->data_c();
  int32_t *orig_input_shape_ptr = static_cast<int32_t *>(orig_input_shape_tensor_data_ptr);
  MS_LOG(ERROR) << "ckdebug-avgpoolgrad the orig_input_shape is " << orig_input_shape_ptr[0] << orig_input_shape_ptr[1]
                << orig_input_shape_ptr[2] << orig_input_shape_ptr[3];
  std::vector<int64_t> orig_shape = {orig_input_shape_ptr[0], orig_input_shape_ptr[1], orig_input_shape_ptr[2],
                                     orig_input_shape_ptr[3]};

  int64_t format = CheckAndConvertUtils::GetAndCheckFormat(primitive->GetAttr("format"));
  std::vector<int64_t> kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kKernelSize));
  // Process attr mapping problems from mindspore to ai_cpu
  // kernel_size -> ksize
  // pad_mode -> padding
  if (format == NHWC) {
    std::vector<int64_t> ksize_NHWC = {kernel_size[0], kernel_size[2], kernel_size[3], kernel_size[1]};
    (void)primitive->AddAttr("ksize", MakeValue(ksize_NHWC));
  } else if (format == NCHW) {
    std::vector<int64_t> ksize_NCHW = {kernel_size[0], kernel_size[1], kernel_size[2], kernel_size[3]};
    (void)primitive->AddAttr("ksize", MakeValue(ksize_NCHW));
  } else {
    MS_LOG(EXCEPTION) << "data_format for op_AvgPoolGrad is invalid.";
  }
  auto pad_mode_value = (primitive->GetAttr(kPadMode));
  auto pad_mode = PadMode(GetValue<int64_t>(pad_mode_value));
  if (pad_mode == VALID) {
    (void)primitive->AddAttr("padding", MakeValue("VALID"));
  } else if (pad_mode == SAME) {
    (void)primitive->AddAttr("padding", MakeValue("SAME"));
  } else {
    MS_LOG(EXCEPTION) << "pad_mode for op_AvgPoolGrad is invalid.";
  }

  return std::make_shared<abstract::Shape>(orig_shape);
}
TypePtr AvgPoolGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr arg) { return arg == nullptr; })) {
    MS_LOG(EXCEPTION) << "nullptr";
  }
  auto name = prim->name();
  auto orig_input_shape_type = input_args[0]->BuildType();
  auto input_grad_type = input_args[1]->BuildType();
  const std::set<TypePtr> orig_input_shape_valid_type = {kInt32};
  const std::set<TypePtr> input_grad_valid_type = {kFloat16, kFloat32, kFloat64};

  CheckAndConvertUtils::CheckTensorTypeValid("orig_input_shape", orig_input_shape_type, orig_input_shape_valid_type,
                                             prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("input_grad", input_grad_type, input_grad_valid_type, prim->name());
  return input_grad_type;
}

AbstractBasePtr AvgPoolGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_LOG(ERROR) << "ckdebugavg infer angpoolgrad";
  return std::make_shared<abstract::AbstractTensor>(AvgPoolGradInferType(primitive, input_args),
                                                    AvgPoolGradInferShape(primitive, input_args)->shape());
}
REGISTER_PRIMITIVE_EVAL_IMPL(AvgPoolGrad, prim::kPrimAvgPoolGrad, AvgPoolGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
