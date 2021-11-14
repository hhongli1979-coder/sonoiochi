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

#include "ops/conv3d_backprop_input.h"
#include <algorithm>
#include <set>
#include <unordered_map>
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr Conv3DBackpropInputInferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, kInputNum, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const int64_t kInputDimension = 5;
  auto w_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto dout_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto x_size = GetValue<std::vector<int64_t>>(input_args[kInputIndex2]->BuildValue());
  std::set<TypePtr> x_val_type = {kTuple};
  // std::set<TypePtr> x_element_val_type = {kInt};
  auto x_size_type = input_args[kInputIndex2]->BuildType();
  
  (void)CheckAndConvertUtils::CheckInteger("w_shape size", w_shape.size(), kEqual, kInputDimension, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dout_shape size", dout_shape.size(), kEqual, kInputDimension, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input_size_value size", x_size.size(), kEqual, kInputDimension,
                                           prim_name);
  // for (size_t i = 0; i < x_size.size(); i++) {
  //   (void)CheckAndConvertUtils::CheckTypeValid("x_element_size", x_size_type, x_val_type, prim_name);
  // }                                         
  (void)CheckAndConvertUtils::CheckTypeValid("x_size", x_size_type, x_val_type, prim_name);
  (void)CheckAndConvertUtils::CheckValue("filter's batch", w_shape[0], kEqual, dout_shape[1], prim_name);
  (void)CheckAndConvertUtils::CheckValue("filter's channel", w_shape[1], kEqual, x_size[1], prim_name);
  (void)CheckAndConvertUtils::CheckValue("input_size's batch", x_size[0], kEqual, dout_shape[0], prim_name);

  // if (*weight_shape[0] != *dout_shape[1]) {
  //     MS_EXCEPTION(ValueError) << prim_name << " evaluator arg filter's channel " << weight_shape[0]->ToString()
  //                              << " are not consistent with dout's channel " << dout_shape[1]->ToString();
  // }
  // if (*weight_shape[1] != *input_size_value[1]) {
  //     MS_EXCEPTION(ValueError) << prim_name << " evaluator arg filter's batch " << weight_shape[1]->ToString()
  //                              << " are not consistent with input_size's channel " << input_size_value[1]->ToString();
  // }
  // if (*input_size_value[0] != *dout_shape[0]) {
  //     MS_EXCEPTION(ValueError) << prim_name << " evaluator arg input_size's batch " << input_size_value[0]->ToString()
  //                              << " are not consistent with dout's batch " << dout_shape[0]->ToString();
  // }
  auto kernel = GetValue<std::vector<Int64ImmPtr>>(primitive->GetAttr(kKernelSize));
  auto kernel_d = kernel[0]->value();
  auto kernel_h = kernel[1]->value();
  auto kernel_w = kernel[2]->value();
  auto stride = GetValue<std::vector<Int64ImmPtr>>(primitive->GetAttr(kStride));
  auto stride_d = stride[2]->value();
  auto stride_h = stride[3]->value();
  auto stride_w = stride[4]->value();
  auto dilation = GetValue<std::vector<Int64ImmPtr>>(primitive->GetAttr(kDilation));
  auto dilation_d = dilation[2]->value();
  auto dilation_h = dilation[3]->value();
  auto dilation_w = dilation[4]->value();
  auto pad_mode = GetValue<std::string>(primitive->GetAttr(kPadMode));
  // set the max shape and min shape of output
  std::vector<int64_t> x_size_max;
  std::vector<int64_t> x_size_min;
  for (size_t i = 0; i < x_size.size(); i++) {
    x_size_max.emplace_back(x_size[i]);
    x_size_min.emplace_back(1);
  }

  if (pad_mode == "valid") {
    std::unordered_map<std::string, ValuePtr> attrs;
    attrs.emplace(kPadList, MakeValue(std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
    primitive->SetAttrs(attrs);
  }
  if (pad_mode == "same") {
    auto pad_needed_d =
      std::max((int64_t)(0), (dout_shape[2] - 1) * stride_d + dilation_d * (kernel_d - 1) + 1 - x_size[2]);
    auto pad_head = (int64_t)std::floor(pad_needed_d * 1.0 / 2);
    auto pad_tail = pad_needed_d - pad_head;

    auto pad_needed_h =
      std::max((int64_t)(0), (dout_shape[3] - 1) * stride_h + dilation_h * (kernel_h - 1) + 1 - x_size[3]);
    auto pad_top = (int64_t)std::floor(pad_needed_h * 1.0 / 2);
    auto pad_bottom = pad_needed_h - pad_top;

    auto pad_needed_w =
      std::max((int64_t)(0), (dout_shape[4] - 1) * stride_w + dilation_w * (kernel_w - 1) + 1 - x_size[4]);
    auto pad_left = (int64_t)std::floor(pad_needed_w * 1.0 / 2);
    auto pad_right = pad_needed_h - pad_left;

    std::unordered_map<std::string, ValuePtr> attrs1;
    std::vector<int64_t> pad_list = {pad_head, pad_tail, pad_top, pad_bottom, pad_left, pad_right};
    attrs1.emplace(kPadList, MakeValue(pad_list));
    primitive->SetAttrs(attrs1);
  }
  return std::make_shared<abstract::Shape>(x_size,x_size_min,x_size_max);
}

TypePtr Conv3DBackpropInputInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto w_type = input_args[kInputIndex0]->BuildType();
  auto dout_type = input_args[kInputIndex1]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  // weigth dout must have the same type 
  std::map<std::string, TypePtr> args;
  (void)args.insert({"w_type", w_type});
  (void)args.insert({"dout_type", dout_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
  return dout_type;
}
}  // namespace

AbstractBasePtr Conv3DBackpropInputInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto infer_shape = Conv3DBackpropInputInferShape(primitive, input_args);
  auto infer_type = Conv3DBackpropInputInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Conv3DBackpropInput, prim::kPrimConv3DBackpropInput, Conv3DBackpropInputInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
