/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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

#include "ops/fusion/max_pool_fusion.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "ops/max_pool.h"
#include "ops/fusion/avg_pool_fusion.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
void MaxPoolFusion::Init(const std::vector<int64_t> &kernel_size, const std::vector<int64_t> &stride,
                         const PadMode &pad_mode, const Format &format, const std::vector<int64_t> &pad,
                         const RoundMode &round_mode, const bool global, const ActivationType activation_type) {
  this->set_pad_mode(pad_mode);
  this->set_kernel_size(kernel_size);
  this->set_strides(stride);
  this->set_format(format);
  this->set_pad(pad);
  this->set_round_mode(round_mode);
  this->set_global(global);
  this->set_activation_type(activation_type);
}

void MaxPoolFusion::set_global(const bool global) { (void)AddAttr(kGlobal, api::MakeValue(global)); }

void MaxPoolFusion::set_activation_type(ActivationType activation_type) {
  int64_t swi = activation_type;
  (void)this->AddAttr(kActivationType, api::MakeValue(swi));
}

bool MaxPoolFusion::get_global() const {
  auto value_ptr = GetAttr(kGlobal);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<bool>(value_ptr);
}

ActivationType MaxPoolFusion::get_activation_type() const {
  auto value_ptr = GetAttr(kActivationType);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return ActivationType(GetValue<int64_t>(value_ptr));
}

MIND_API_OPERATOR_IMPL(MaxPoolFusion, MaxPool);

namespace {
int64_t CeilDiv(int64_t a, int64_t b) {
  if (b == 0) {
    MS_EXCEPTION(ValueError) << "The number can not be divided by zero.";
  }
  int64_t result = a / b;
  if (a % b != 0) {
    result += 1;
  }
  return result;
}

abstract::ShapePtr PoolFusionInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  std::vector<int64_t> kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kKernelSize));
  std::vector<int64_t> strides = GetValue<std::vector<int64_t>>(primitive->GetAttr(kStrides));
  (void)CheckAndConvertUtils::CheckPositiveVector("kernel_size", kernel_size, op_name);
  (void)CheckAndConvertUtils::CheckPositiveVector("strides", strides, op_name);
  int64_t pad_mode_int = 0;
  CheckAndConvertUtils::GetPadModEnumValue(primitive->GetAttr(kPadMode), &pad_mode_int, true);
  PadMode pad_mode = static_cast<PadMode>(pad_mode_int);

  (void)CheckAndConvertUtils::CheckValue<size_t>("length of kernel_size", kernel_size.size(), kEqual, kSize2, op_name);
  (void)CheckAndConvertUtils::CheckValue<size_t>("length of strides", strides.size(), kEqual, kSize2, op_name);

  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  if (shape_map.empty()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the input should exist, but missed.";
  }
  auto in_shape = shape_map[kShape];
  if (IsDynamicRank(in_shape)) {
    std::vector<int64_t> out_shape = {-2};
    return std::make_shared<abstract::Shape>(out_shape);
  }
  (void)CheckAndConvertUtils::CheckValue<size_t>("length of input", in_shape.size(), kEqual, kSize4, op_name);

  bool global = GetValue<bool>(primitive->GetAttr(kGlobal));
  if (global) {
    kernel_size[0] = in_shape[kFormatNCHWIndexH];
    kernel_size[1] = in_shape[kFormatNCHWIndexW];
  }
  int64_t out_h = 0, out_w = 0;
  if (pad_mode == PadMode::SAME) {
    out_h = in_shape[kFormatNCHWIndexH] == -1 ? -1 : CeilDiv(in_shape[kFormatNCHWIndexH], strides[0]);
    out_w = in_shape[kFormatNCHWIndexW] == -1 ? -1 : CeilDiv(in_shape[kFormatNCHWIndexW], strides[1]);
  } else if (pad_mode == PadMode::VALID) {
    out_h = in_shape[kFormatNCHWIndexH] == -1
              ? -1
              : CeilDiv((in_shape[kFormatNCHWIndexH] - (kernel_size[0] - 1)), strides[0]);
    out_w = in_shape[kFormatNCHWIndexW] == -1
              ? -1
              : CeilDiv((in_shape[kFormatNCHWIndexW] - (kernel_size[1] - 1)), strides[1]);
  } else {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the pad_mode should be same or valid, but got "
                             << pad_mode << ".";
  }

  std::vector<int64_t> out_shape = {in_shape[kFormatNCHWIndexN], in_shape[kFormatNCHWIndexC], out_h, out_w};
  return std::make_shared<abstract::Shape>(out_shape);
}
}  // namespace

class PoolFusionInfer : public AGMaxPoolInfer {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return PoolFusionInferShape(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(MaxPoolFusion, prim::kPrimMaxPoolFusion, PoolFusionInfer, false);
REGISTER_PRIMITIVE_OP_INFER_IMPL(AvgPoolFusion, prim::kPrimAvgPoolFusion, PoolFusionInfer, false);
}  // namespace ops
}  // namespace mindspore
