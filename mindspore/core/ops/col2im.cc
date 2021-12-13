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

#include "ops/col2im.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {

std::vector<int64_t> Col2Im::get_kernel_size() const { return GetValue<std::vector<int64_t>>(GetAttr(kKernelSize)); }
void Col2Im::set_kernel_size(const std::vector<int64_t> &kernel_size) {
  (void)this->AddAttr(kKernelSize,
                      MakeValue(CheckAndConvertUtils::CheckPositiveVector(kKernelSize, kernel_size, this->name())));
}

std::vector<int64_t> Col2Im::get_dilation() const { return GetValue<std::vector<int64_t>>(GetAttr(kDilation)); }
void Col2Im::set_dilation(const std::vector<int64_t> &dilation) {
  (void)this->AddAttr(kDilation,
                      MakeValue(CheckAndConvertUtils::CheckPositiveVector(kDilation, dilation, this->name())));
}

std::vector<int64_t> Col2Im::get_padding() const { return GetValue<std::vector<int64_t>>(GetAttr(kPadding)); }
void Col2Im::set_padding(const std::vector<int64_t> &padding) {
  (void)this->AddAttr(kPadding, MakeValue(CheckAndConvertUtils::CheckPositiveVector(kPadding, padding, this->name())));
}

std::vector<int64_t> Col2Im::get_stride() const { return GetValue<std::vector<int64_t>>(GetAttr(kStride)); }
void Col2Im::set_stride(const std::vector<int64_t> &stride) {
  (void)this->AddAttr(kStride, MakeValue(CheckAndConvertUtils::CheckPositiveVector(kStride, stride, this->name())));
}
void Col2Im::Init(const std::vector<int64_t> &kernel_size, const std::vector<int64_t> &dilation,
                  const std::vector<int64_t> &padding, const std::vector<int64_t> &stride) {
  this->set_kernel_size(kernel_size);
  this->set_dilation(dilation);
  this->set_padding(padding);
  this->set_stride(stride);
}

namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack())[kShape];
  auto output_size_value = GetValue<std::vector<int64_t>>(input_args[1]->GetValueTrack());
  const int64_t x_size = 4;
  const int64_t attr_size = 2;
  (void)CheckAndConvertUtils::CheckInteger("x_rank", SizeToLong(x_shape.size()), kEqual, x_size, op_name);
  auto batch = x_shape[0];
  auto channel = x_shape[1];
  auto kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kKernelSize));
  auto dilation = GetValue<std::vector<int64_t>>(primitive->GetAttr(kDilation));
  auto padding = GetValue<std::vector<int64_t>>(primitive->GetAttr(kPadding));
  auto stride = GetValue<std::vector<int64_t>>(primitive->GetAttr(kStride));
  (void)CheckAndConvertUtils::CheckInteger("kernel_size", SizeToLong(kernel_size.size()), kEqual, attr_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("dilation", SizeToLong(dilation.size()), kEqual, attr_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("padding", SizeToLong(padding.size()), kEqual, attr_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("stride", SizeToLong(stride.size()), kEqual, attr_size, op_name);
  if (std::any_of(kernel_size.begin(), kernel_size.end(), [](int64_t tmp) { return tmp <= 0; })) {
    MS_LOG(EXCEPTION) << "kernel_size is not valid, kernel size must be positive.";
  }
  if (std::any_of(dilation.begin(), dilation.end(), [](int64_t tmp) { return tmp <= 0; })) {
    MS_LOG(EXCEPTION) << "dilation is not valid, dilation must be positive.";
  }
  if (std::any_of(padding.begin(), padding.end(), [](int64_t tmp) { return tmp <= 0; })) {
    MS_LOG(EXCEPTION) << "padding is not valid, padding must be positive.";
  }
  if (std::any_of(stride.begin(), stride.end(), [](int64_t tmp) { return tmp <= 0; })) {
    MS_LOG(EXCEPTION) << "stride is not valid, stride must be positive.";
  }
  std::vector<int64_t> y_shape = {batch, channel, output_size_value[0], output_size_value[1]};

  return std::make_shared<abstract::Shape>(y_shape);
}

TypePtr InferType(const std::vector<AbstractBasePtr> &input_args) { return input_args[0]->BuildType(); }
}  // namespace

AbstractBasePtr Col2ImlInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  return std::make_shared<abstract::AbstractTensor>(InferType(input_args), InferShape(primitive, input_args)->shape());
}
REGISTER_PRIMITIVE_EVAL_IMPL(Col2Im, prim::kPrimCol2Im, Col2ImInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
