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

#include "ops/conv3d_backprop_filter.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <iostream>
#include <vector>
#include <map>
#include <unordered_map>
#include "ir/dtype/tensor_type.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

using mindspore::abstract::Shape;
namespace mindspore {
namespace ops {
namespace {
void GetAttrs(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args, std::vector<int64_t> *kernel_size, std::vector<int64_t> *strides,
              std::vector<int64_t> *dilation, int64_t *pad_mode) {
  MS_EXCEPTION_IF_NULL(primitive);
  // attr kernel size
// ######################################################
  constexpr auto kdilation = "dilations";
  auto tx_shape = input_args[0]->BuildShape();
  auto tdout_shape = input_args[1]->BuildShape();
  auto tw_size_shape = input_args[2]->BuildValue();
  auto tx_type = input_args[0]->BuildType();
  auto tdout_type = input_args[1]->BuildType();
  auto tw_size_type = input_args[2]->BuildType();
  MS_LOG(ERROR)<< "GetAttrs";
  MS_LOG(ERROR)<< "x_shape " << tx_shape->ToString();
  MS_LOG(ERROR)<< "dout_shape " << tdout_shape->ToString();
  MS_LOG(ERROR)<< "w_size_shape " << tw_size_shape->ToString();
  MS_LOG(ERROR)<< "x_type " << tx_type->ToString();
  MS_LOG(ERROR)<< "dout_type " << tdout_type->ToString();
  MS_LOG(ERROR)<< "w_size_type " << tw_size_type->ToString();
  MS_LOG(ERROR)<< "dilation " << primitive->GetAttr(kdilation)->ToString();
  MS_LOG(ERROR)<< "kernel " << primitive->GetAttr(kKernelSize)->ToString();
  MS_LOG(ERROR)<< "strides " << primitive->GetAttr(kStride)->ToString();
  // ######################################################
  *kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kKernelSize));
  std::cout << "kernel\t" << *kernel_size << std::endl;
  // attr strides
  *strides = GetValue<std::vector<int64_t>>(primitive->GetAttr(kStrides));
  std::cout << "strides\t" << *strides << std::endl;
  if (std::any_of(strides->begin(), strides->end(), [](int64_t stride) { return stride <= 0; })) {
    MS_EXCEPTION(ValueError) << "invalid strides, strides must be all positive.";
  }
  // attr dilation
  *dilation = GetValue<std::vector<int64_t>>(primitive->GetAttr(kdilation));
  std::cout << "dilation\t" << *dilation << std::endl;
  // attr pad_mode
  CheckAndConvertUtils::GetPadModEnumValue(primitive->GetAttr(kPadMode), pad_mode, true);
}

abstract::ShapePtr Conv3DBackpropFilterInferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  constexpr auto kdilation = "dilations";
  // ######################################################
  auto tx_shape = input_args[0]->BuildShape();
  auto tdout_shape = input_args[1]->BuildShape();
  auto tw_size_shape = input_args[2]->BuildValue();
  auto tx_type = input_args[0]->BuildType();
  auto tdout_type = input_args[1]->BuildType();
  auto tw_size_type = input_args[2]->BuildType();
  MS_LOG(ERROR)<< "x_shape " << tx_shape->ToString();
  MS_LOG(ERROR)<< "dout_shape " << tdout_shape->ToString();
  MS_LOG(ERROR)<< "w_size_shape " << tw_size_shape->ToString();
  MS_LOG(ERROR)<< "x_type " << tx_type->ToString();
  MS_LOG(ERROR)<< "dout_type " << tdout_type->ToString();
  MS_LOG(ERROR)<< "w_size_type " << tw_size_type->ToString();
  MS_LOG(ERROR)<< "dilation " << primitive->GetAttr(kdilation)->ToString();
  MS_LOG(ERROR)<< "kernel " << primitive->GetAttr(kKernelSize)->ToString();
  MS_LOG(ERROR)<< "strides " << primitive->GetAttr(kStride)->ToString();
  // ######################################################

  std::set<TypePtr> w_val_type = {kTuple};
  auto w_size_type = input_args[kInputIndex2]->BuildType();
  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  auto dout_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape());
  auto x_shape = x_shape_map[kShape];
  auto dout_shape = dout_shape_map[kShape];
  CheckAndConvertUtils::CheckTypeValid("w_size", w_size_type, w_val_type, prim_name);

  auto w_size = GetValue<std::vector<int64_t>>(input_args[kInputIndex2]->BuildValue());
  std::vector<int64_t> w_size_max;
  std::vector<int64_t> w_size_min;
  for (size_t i = 0; i < w_size.size(); i++) {
    w_size_max.emplace_back(w_size[i]);
    w_size_min.emplace_back(1);
  }
  (void)CheckAndConvertUtils::CheckValue("filter's batch", w_size[0], kEqual, dout_shape[1], prim_name);
  (void)CheckAndConvertUtils::CheckValue("filter's channel", w_size[1], kEqual, x_shape[1], prim_name);
  (void)CheckAndConvertUtils::CheckValue("input_size's batch", x_shape[0], kEqual, dout_shape[0], prim_name);
  std::vector<int64_t> kernel;
  std::vector<int64_t> stride;
  std::vector<int64_t> dilation;
  int64_t pad_mode = 0;
  GetAttrs(primitive, input_args, &kernel, &stride, &dilation, &pad_mode);
  std::cout << "##################" << kernel << "#############" << stride << std::endl;

  int64_t kernel_d = kernel[0];
  int64_t kernel_h = kernel[1];
  int64_t kernel_w = kernel[2];
  int64_t stride_d = stride[kInputIndex2];
  int64_t stride_h = stride[kInputIndex3];
  int64_t stride_w = stride[kInputIndex4];
  int64_t dilation_d = dilation[kInputIndex2];
  int64_t dilation_h = dilation[kInputIndex3];
  int64_t dilation_w = dilation[kInputIndex4];
  if (pad_mode == PadMode::VALID) {
    std::unordered_map<std::string, ValuePtr> attrs;
    attrs.emplace(kPadList, MakeValue(std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
    primitive->SetAttrs(attrs);
  }
  if (pad_mode == PadMode::SAME) {
    auto pad_needed_d =
      std::max((int64_t)(0), (dout_shape[2] - 1) * stride_d + dilation_d * (kernel_d - 1) + 1 - x_shape[2]);
    auto pad_head = (int64_t)std::floor(pad_needed_d * 1.0 / 2);
    auto pad_tail = pad_needed_d - pad_head;

    auto pad_needed_h =
      std::max((int64_t)(0), (dout_shape[3] - 1) * stride_h + dilation_h * (kernel_h - 1) + 1 - x_shape[3]);
    auto pad_top = (int64_t)std::floor(pad_needed_h * 1.0 / 2);
    auto pad_bottom = pad_needed_h - pad_top;

    auto pad_needed_w =
      std::max((int64_t)(0), (dout_shape[4] - 1) * stride_w + dilation_w * (kernel_w - 1) + 1 - x_shape[4]);
    auto pad_left = (int64_t)std::floor(pad_needed_w * 1.0 / 2);
    auto pad_right = pad_needed_h - pad_left;

    std::unordered_map<std::string, ValuePtr> attrs1;
    std::vector<int64_t> pad_list = {pad_head, pad_tail, pad_top, pad_bottom, pad_left, pad_right};
    attrs1.emplace(kPadList, MakeValue(pad_list));
    primitive->SetAttrs(attrs1);
  }
  return std::make_shared<abstract::Shape>(w_size, w_size_min, w_size_max);
}

TypePtr Conv3DBackpropFilterInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  std::map<std::string, TypePtr> type_dict;
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto dout_type = input_args[kInputIndex1]->BuildType();
  type_dict.emplace("x", x_type);
  type_dict.emplace("dout", dout_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(type_dict, valid_types, prim_name);
  return kFloat32;
}
}  // namespace

AbstractBasePtr Conv3DBackpropFilterInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  const int64_t inputNum = 3;
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("Conv3DBackpropFilter infer", SizeToLong(input_args.size()), kGreaterEqual,
                                           inputNum, prim_name);
  auto infer_shape = Conv3DBackpropFilterInferShape(primitive, input_args);
  auto infer_type = Conv3DBackpropFilterInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Conv3DBackpropFilter, prim::kPrimConv3DBackpropFilter, Conv3DBackpropFilterInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
