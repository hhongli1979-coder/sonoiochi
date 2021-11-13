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

#include "ops/conv3d_transpose.h"

#include <string>
#include <algorithm>
#include <memory>
#include <set>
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

int64_t _DeconvOutputLength(int64_t input_length, int64_t kernel_size, int64_t stride_size, int64_t dilation_size) {
  int64_t filter_size = kernel_size + (kernel_size - 1) * (dilation_size - 1);
  int64_t length = 0;
  if (filter_size - stride_size > 0) {
    length = input_length * stride_size + filter_size - stride_size;
  } else {
    length = input_length * stride_size;
  }
  return length;
}

void GetAttrs(const PrimitivePtr &primitive, std::vector<int64_t> *kernel_size, std::vector<int64_t> *strides,
              std::vector<int64_t> *dilation, int64_t *pad_mode) {
  MS_EXCEPTION_IF_NULL(primitive);
  // attr kernel size
  *kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kKernelSize));
  // attr strides
  *strides = GetValue<std::vector<int64_t>>(primitive->GetAttr(kStrides));
  if (std::any_of(strides->begin(), strides->end(), [](int64_t stride) { return stride <= 0; })) {
    MS_EXCEPTION(ValueError) << "invalid strides, strides must be all positive.";
  }
  // attr dilation
  *dilation = GetValue<std::vector<int64_t>>(primitive->GetAttr(kDilation));
  // attr pad_mode
  CheckAndConvertUtils::GetPadModEnumValue(primitive->GetAttr(kPadMode), pad_mode, true);
}

abstract::ShapePtr Conv3DTransposeInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto w_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];

  (void)CheckAndConvertUtils::CheckValue("weight rank", SizeToInt(x_shape.size()), kEqual, 5, prim_name);
  (void)CheckAndConvertUtils::CheckValue("x rank", SizeToInt(w_shape.size()), kEqual, 5, prim_name);
  (void)CheckAndConvertUtils::CheckValue("filter's batch", w_shape[0], kEqual, x_shape[1], prim_name);

  std::vector<int64_t> kernel;
  std::vector<int64_t> stride;
  std::vector<int64_t> dilation;
  int64_t pad_mode = 0;
  GetAttrs(primitive, &kernel, &stride, &dilation, &pad_mode);

  int64_t kernel_d = kernel[kInputIndex0];
  int64_t kernel_h = kernel[kInputIndex1];
  int64_t kernel_w = kernel[kInputIndex2];
  int64_t stride_d = stride[kInputIndex2];
  int64_t stride_h = stride[kInputIndex3];
  int64_t stride_w = stride[kInputIndex4];
  int64_t dilation_d = dilation[kInputIndex2];
  int64_t dilation_h = dilation[kInputIndex3];
  int64_t dilation_w = dilation[kInputIndex4];

  int64_t d_out = 0;
  int64_t h_out = 0;
  int64_t w_out = 0;
  std::unordered_map<std::string, ValuePtr> attrs;
  if (pad_mode == PadMode::VALID) {
    d_out = _DeconvOutputLength(x_shape[2], kernel_d, stride_d, dilation_d);
    h_out = _DeconvOutputLength(x_shape[3], kernel_h, stride_h, dilation_h);
    w_out = _DeconvOutputLength(x_shape[4], kernel_w, stride_w, dilation_w);
    attrs.emplace(kPadList, MakeValue(std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
    attrs.emplace(kOutputPaddings, MakeValue(std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
  }
  if (pad_mode == PadMode::SAME) {
    d_out = x_shape[2] * stride_d;
    h_out = x_shape[3] * stride_h;
    w_out = x_shape[4] * stride_w;
    int64_t pad_needed_d = std::max<int64_t>(0, (x_shape[2] - 1) * stride_d + dilation_d * (kernel_d - 1) + 1 - d_out);
    int64_t pad_head = std::floor(pad_needed_d / 2);
    int64_t pad_tail = pad_needed_d - pad_head;
    int64_t pad_needed_h = std::max<int64_t>(0, (x_shape[3] - 1) * stride_h + dilation_h * (kernel_h - 1) + 1 - h_out);
    int64_t pad_top = std::floor(pad_needed_h / 2);
    int64_t pad_bottom = pad_needed_h - pad_top;
    int64_t pad_needed_w = std::max<int64_t>(0, (x_shape[4] - 1) * stride_w + dilation_w * (kernel_w - 1) + 1 - w_out);
    int64_t pad_left = std::floor(pad_needed_w / 2);
    int64_t pad_right = pad_needed_w - pad_head;
    attrs.emplace(kPadList,
                  MakeValue(std::vector<int64_t>{pad_head, pad_tail, pad_top, pad_bottom, pad_left, pad_right}));
    attrs.emplace(kOutputPaddings, MakeValue(std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
  }
  if (pad_mode == PadMode::PAD) {
    std::vector<int64_t> pad_list = GetValue<std::vector<int64_t>>(primitive->GetAttr(kPadList));
    std::vector<int64_t> output_paddings = GetValue<std::vector<int64_t>>(primitive->GetAttr(kOutputPaddings));
    int64_t pad_head = pad_list[0];
    int64_t pad_tail = pad_list[1];
    int64_t pad_top = pad_list[2];
    int64_t pad_bottom = pad_list[3];
    int64_t pad_left = pad_list[4];
    int64_t pad_right = pad_list[5];
    d_out = (x_shape[2] - 1) * stride_d - (pad_head + pad_tail) + dilation_d * (kernel_d - 1) + output_paddings[2] + 1;
    h_out = (x_shape[3] - 1) * stride_h - (pad_top + pad_bottom) + dilation_h * (kernel_h - 1) + output_paddings[3] + 1;
    w_out = (x_shape[4] - 1) * stride_w - (pad_left + pad_right) + dilation_w * (kernel_w - 1) + output_paddings[4] + 1;
  }
  int64_t group = GetValue<int64_t>(primitive->GetAttr(kGroup));
  auto output_shape = std::vector<int64_t>{x_shape[0], w_shape[1] * group, d_out, h_out, w_out};
  attrs.emplace(kInputSize, MakeValue(output_shape));
  primitive->SetAttrs(attrs);
  std::vector<int64_t> output_shape_max;
  std::vector<int64_t> output_shape_min;
  for (size_t i = 0; i < output_shape.size(); i++) {
    output_shape_max.emplace_back(output_shape[i]);
    output_shape_min.emplace_back(1);
  }
  return std::make_shared<abstract::Shape>(output_shape, output_shape_max, output_shape_min);
}

TypePtr Conv3DTransposeInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  std::map<std::string, TypePtr> type_dict;
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto w_type = input_args[kInputIndex1]->BuildType();
  type_dict.emplace("x", x_type);
  type_dict.emplace("w", w_type);
  return CheckAndConvertUtils::CheckTensorTypeSame(type_dict, valid_types, prim_name);
}
}  // namespace

AbstractBasePtr Conv3DTransposeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("Conv3DTranspose infer", SizeToLong(input_args.size()), kGreaterEqual,
                                           kInputNum, prim_name);
  auto infer_shape = Conv3DTransposeInferShape(primitive, input_args);
  auto infer_type = Conv3DTransposeInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Conv3DTranspose, prim::kPrimConv3DTranspose, Conv3DTransposeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore