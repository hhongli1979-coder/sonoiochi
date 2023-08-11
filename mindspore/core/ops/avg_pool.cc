/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "ops/avg_pool.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/tensor_type.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/conv_pool_ops.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
void AvgPool::set_pad_mode(const PadMode &pad_mode) {
  int64_t swi = pad_mode;
  (void)this->AddAttr(kPadMode, api::MakeValue(swi));
}

PadMode AvgPool::get_pad_mode() const { return PadMode(GetValue<int64_t>(GetAttr(kPadMode))); }
void AvgPool::set_kernel_size(const std::vector<int64_t> &kernel_size) {
  (void)this->AddAttr(
    kKernelSize, api::MakeValue(CheckAndConvertUtils::CheckPositiveVector(kKernelSize, kernel_size, this->name())));
}

std::vector<int64_t> AvgPool::get_kernel_size() const { return GetValue<std::vector<int64_t>>(GetAttr(kKernelSize)); }
void AvgPool::set_strides(const std::vector<int64_t> &strides) {
  (void)this->AddAttr(kStrides,
                      api::MakeValue(CheckAndConvertUtils::CheckPositiveVector(kStrides, strides, this->name())));
}

std::vector<int64_t> AvgPool::get_strides() const { return GetValue<std::vector<int64_t>>(GetAttr(kStrides)); }

void AvgPool::set_format(const Format &format) {
  int64_t f = format;
  (void)this->AddAttr(kFormat, api::MakeValue(f));
}

Format AvgPool::get_format() const { return Format(GetValue<int64_t>(GetAttr(kFormat))); }

void AvgPool::set_pad(const std::vector<int64_t> &pad) { (void)this->AddAttr(kPad, api::MakeValue(pad)); }

std::vector<int64_t> AvgPool::get_pad() const {
  auto value_ptr = GetAttr(kPad);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void AvgPool::set_round_mode(const RoundMode &round_mode) {
  int64_t swi = round_mode;
  (void)this->AddAttr(kRoundMode, api::MakeValue(swi));
}

RoundMode AvgPool::get_round_mode() const {
  auto value_ptr = GetAttr(kRoundMode);
  return RoundMode(GetValue<int64_t>(value_ptr));
}

void AvgPool::Init(const std::vector<int64_t> &kernel_size, const std::vector<int64_t> &stride, const PadMode &pad_mode,
                   const Format &format, const std::vector<int64_t> &pad, const RoundMode &round_mode) {
  this->set_pad_mode(pad_mode);
  this->set_kernel_size(kernel_size);
  this->set_strides(stride);
  this->set_format(format);
  this->set_pad(pad);
  this->set_round_mode(round_mode);
}

namespace {
abstract::ShapePtr AvgPoolInferShape(const PrimitivePtr &primitive, const std::vector<KernelTensor *> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, op_name);

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  const auto &in_shape = input_args[kInputIndex0]->shape();

  if (IsDynamicRank(in_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
  }

  const int64_t x_size = 4;
  const int64_t attr_size = 4;
  (void)CheckAndConvertUtils::CheckInteger("x_rank", SizeToLong(in_shape.size()), kEqual, x_size, op_name);

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex4]);
  auto format_opt = input_args[kInputIndex4]->GetValue<int64_t>();
  if (!format_opt.has_value()) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{
      in_shape[0], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny});
  }

  mindspore::Format format = static_cast<mindspore::Format>(format_opt.value());
  CheckAndConvertUtils::CheckFormat(format);

  int64_t batch = in_shape[kInputIndex0];
  int64_t channel;
  int64_t in_h;
  int64_t in_w;
  if (format == NCHW) {
    channel = in_shape[kInputIndex1];
    in_h = in_shape[kInputIndex2];
    in_w = in_shape[kInputIndex3];
  } else {
    channel = in_shape[kInputIndex3];
    in_h = in_shape[kInputIndex1];
    in_w = in_shape[kInputIndex2];
  }

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex3]);
  auto kernel_size_opt = input_args[kInputIndex1]->GetValue<std::vector<int64_t>>();
  auto strides_opt = input_args[kInputIndex2]->GetValue<std::vector<int64_t>>();
  auto pad_mode_opt = input_args[kInputIndex3]->GetValue<int64_t>();
  if (!kernel_size_opt.has_value() || !pad_mode_opt.has_value() || !strides_opt.has_value()) {
    if (format == NHWC) {
      return std::make_shared<abstract::Shape>(
        std::vector<int64_t>{batch, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, channel});
    }
    return std::make_shared<abstract::Shape>(
      std::vector<int64_t>{batch, channel, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny});
  }
  const std::vector<int64_t> &kernel_size = kernel_size_opt.value();
  mindspore::PadMode pad_mode = static_cast<mindspore::PadMode>(pad_mode_opt.value());
  const std::vector<int64_t> &strides = strides_opt.value();

  (void)CheckAndConvertUtils::CheckInteger("kernel", SizeToLong(kernel_size.size()), kEqual, attr_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("strides", SizeToLong(strides.size()), kEqual, attr_size, op_name);
  if (std::any_of(strides.begin(), strides.end(), [](int64_t stride) { return stride <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', strides must be positive, but it's " << strides << ".";
  }
  if (std::any_of(kernel_size.begin(), kernel_size.end(), [](int64_t size) { return size <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', kernel size must be positive, but it's " << kernel_size << ".";
  }

  auto kernel_h = kernel_size[kInputIndex2];
  auto kernel_w = kernel_size[kInputIndex3];
  auto stride_h = strides[kInputIndex2];
  auto stride_w = strides[kInputIndex3];
  int64_t out_h = abstract::Shape::kShapeDimAny;
  int64_t out_w = abstract::Shape::kShapeDimAny;

  if (pad_mode == VALID) {
    out_h = in_h == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil((in_h - (kernel_h - 1)) / static_cast<float>(stride_h))));
    out_w = in_w == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil((in_w - (kernel_w - 1)) / static_cast<float>(stride_w))));
  } else if (pad_mode == SAME) {
    out_h = in_h == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil(in_h / static_cast<float>(stride_h))));
    out_w = in_w == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil(in_w / static_cast<float>(stride_w))));
  }
  std::vector<int64_t> out_shape;
  if (format == NCHW) {
    out_shape = {batch, channel, out_h, out_w};
  } else {
    out_shape = {batch, out_h, out_w, channel};
  }

  if (!IsDynamic(in_shape)) {
    if (std::any_of(out_shape.begin(), out_shape.end(), [](int64_t a) { return a <= 0; })) {
      MS_LOG(EXCEPTION) << "For Out_Shape values must be positive, but it's " << out_shape << ".";
    }
  }

  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr AvgPoolInferType(const PrimitivePtr &prim, const std::vector<KernelTensor *> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto name = prim->name();
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, name);
  if (std::any_of(input_args.begin(), input_args.end(), [](const KernelTensor *arg) { return arg == nullptr; })) {
    MS_LOG(EXCEPTION) << "For '" << prim->name()
                      << "', the input args used for infer type is necessary, but got missing it.";
  }
  auto input_type = input_args[kInputIndex0]->obj_type();
  MS_EXCEPTION_IF_NULL(input_type);
  auto input_tensor_type = input_type->cast<TensorTypePtr>();
  if (input_tensor_type == nullptr) {
    MS_LOG_EXCEPTION << "For '" << name << "', the input must be a tensor but got " << input_type->ToString() << ".";
  }
  return input_tensor_type->element();
}
}  // namespace

MIND_API_OPERATOR_IMPL(AvgPool, BaseOperator);

// AG means auto generated
class MIND_API AGAvgPoolInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<KernelTensor *> &input_args) const override {
    return AvgPoolInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<KernelTensor *> &input_args) const override {
    return AvgPoolInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(AvgPool, prim::kPrimAvgPool, AGAvgPoolInfer, false);
}  // namespace ops
}  // namespace mindspore
