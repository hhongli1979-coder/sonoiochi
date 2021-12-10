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
#include <iostream>
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
bool isdynamic(const std::vector<int64_t> *s) {
    return std::any_of(s->begin(), s->end(), [](int64_t x) { return x <= 0; });
}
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
  auto input_x = input_args[kInputIndex2];
  auto x_size_value = input_x->BuildValue();
  std::vector<int64_t> x_size;
  if (input_x->isa<abstract::AbstractTensor>()) {
      x_size = CheckAndConvertUtils::CheckTensorIntValue("x_size value", x_size_value, prim_name);
  }else {
      x_size = CheckAndConvertUtils::CheckAttrTupleInt("x_size value", x_size_value, prim_name);
  }
  auto w_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  auto dout_shape_ptr = input_args[kInputIndex1]->BuildShape()->cast<abstract::ShapePtr>();
  (void)CheckAndConvertUtils::CheckInteger("w_shape size", w_shape.size(), kEqual, kInputDimension, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dout_shape size", dout_shape.size(), kEqual, kInputDimension, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input_size_value size", x_size.size(), kEqual, kInputDimension,
                                           prim_name);
  if (!w_shape_ptr->IsDynamic() && !dout_shape_ptr->IsDynamic()) {
    (void)CheckAndConvertUtils::CheckValue("filter's batch", w_shape[0], kEqual, dout_shape[1], prim_name);
  }
  if (!w_shape_ptr->IsDynamic() && !isdynamic(&x_size)) {
    (void)CheckAndConvertUtils::CheckValue("filter's channel", w_shape[1], kEqual, x_size[1], prim_name);
  }
  if (!isdynamic(&x_size) && !dout_shape_ptr->IsDynamic()) {
    (void)CheckAndConvertUtils::CheckValue("input_size's batch", x_size[0], kEqual, dout_shape[0], prim_name);
  }
  auto kernel_size = CheckAndConvertUtils::CheckAttrIntOrTupleInt("kernel_size", primitive->GetAttr(kKernelSize),
                                                                  prim_name);
  auto kernel_d = kernel_size[0];
  auto kernel_h = kernel_size[1];
  auto kernel_w = kernel_size[2];
  auto stride = CheckAndConvertUtils::CheckAttrIntOrTupleInt("stride", primitive->GetAttr("strides"), prim_name);
  auto stride_d = stride[2];
  auto stride_h = stride[3];
  auto stride_w = stride[4];
  auto dilation = CheckAndConvertUtils::CheckAttrIntOrTupleInt("dilation", primitive->GetAttr("dilations"), prim_name);
  auto dilation1 = CheckAndConvertUtils::CheckAttrIntOrTupleInt("dilation1", primitive->GetAttr(kDilation), prim_name);
  auto dilation_d = dilation[2];
  auto dilation_h = dilation[3];
  auto dilation_w = dilation[4];
  int64_t pad_mode;
  CheckAndConvertUtils::GetPadModEnumValue(primitive->GetAttr("pad_mode"), &pad_mode);
  // set the max shape and min shape of output
  std::vector<int64_t> x_size_max;
  std::vector<int64_t> x_size_min;
  for (size_t i = 0; i < x_size.size(); i++) {
    x_size_max.emplace_back(x_size[i]);
    x_size_min.emplace_back(1);
  }
  if (pad_mode == PadMode::VALID) {
    std::unordered_map<std::string, ValuePtr> attrs;
    attrs.emplace(kPadList, MakeValue(std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
    primitive->SetAttrs(attrs);
  }
  if (pad_mode == PadMode::SAME) {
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
    auto pad_right = pad_needed_w - pad_left;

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
