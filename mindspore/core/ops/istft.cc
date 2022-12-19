/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/istft.h"
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(ISTFT, BaseOperator);
class ISTFTInfer : public abstract::OpInferBase {
 private:
  const int64_t kISTFT1DSignalIntput = 2;
  const int64_t kISTFT2DSignalIntput = 3;
  const int64_t kISTFTWindowDim = 1;

 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();

    (void)CheckAndConvertUtils::CheckInteger("[input] number", static_cast<int64_t>(input_args.size()), kEqual,
                                             kISTFT1DSignalIntput, prim_name);
    for (const auto &item : input_args) {
      MS_EXCEPTION_IF_NULL(item);
    }

    auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->GetShapeTrack())[kShape];
    auto window_shape =
      CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->GetShapeTrack())[kShape];

    if (IsDynamic(x_shape) || IsDynamic(window_shape)) {
      return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
    }

    const int64_t n_fft = GetValue<int64_t>(primitive->GetAttr(kNFft));
    const int64_t hop_length = GetValue<int64_t>(primitive->GetAttr(kHopLength));
    const int64_t win_length = GetValue<int64_t>(primitive->GetAttr(kWinLength));
    const int64_t length = GetValue<int64_t>(primitive->GetAttr("length"));
    const bool center = GetValue<bool>(primitive->GetAttr(kCenter));
    const bool onesided = GetValue<bool>(primitive->GetAttr(kOnesided));

    (void)CheckAndConvertUtils::CheckInRange("hop_length", hop_length, kIncludeRight, {0, win_length}, prim_name);
    (void)CheckAndConvertUtils::CheckInRange("win_length", win_length, kIncludeRight, {0, n_fft}, prim_name);

    const auto x_rank = SizeToLong(x_shape.size());
    const int64_t n_frames = x_shape[x_rank - 1];
    const int64_t fft_size = x_shape[x_rank - 2];
    const int64_t expected_signal_length = n_fft + hop_length * (n_frames - 1);
    const int64_t expected_frequency_dimension = onesided ? n_fft / 2 + 1 : n_fft;
    MS_LOG(ERROR) << "expected_signal_length " << expected_signal_length;

    (void)CheckAndConvertUtils::CheckInRange<int64_t>("x_rank", x_rank, kIncludeBoth,
                                                      {kISTFT1DSignalIntput, kISTFT2DSignalIntput}, prim_name);
    CheckAndConvertUtils::CheckInteger("the frequency dimension of input tensor", fft_size, kEqual,
                                       expected_frequency_dimension, prim_name);

    CheckAndConvertUtils::CheckInteger("window_rank", SizeToLong(window_shape.size()), kEqual, kISTFTWindowDim,
                                       prim_name);
    CheckAndConvertUtils::CheckInteger("window", window_shape[0], kEqual, win_length, prim_name);

    int64_t out_signal_length;
    const int64_t default_length = -1000;
    if (length != default_length) {
      (void)CheckAndConvertUtils::CheckInteger("length", length, kGreaterThan, 0, prim_name);
      out_signal_length = length;
    } else {
      out_signal_length = center ? expected_signal_length - 2 * (n_fft / 2) : expected_signal_length;
    }
    MS_LOG(ERROR) << "hop_length : " << hop_length << "\t n_frames : " << n_frames
                  << "\t out_signal_length :" << out_signal_length;
    ShapeVector out_shape{};
    if (x_rank == kISTFT2DSignalIntput) {
      out_shape.emplace_back(x_shape[kInputIndex0]);
    }
    out_shape.emplace_back(out_signal_length);

    return std::make_shared<abstract::Shape>(out_shape);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();

    (void)CheckAndConvertUtils::CheckInteger("[input] number", static_cast<int64_t>(input_args.size()), kEqual,
                                             kISTFT1DSignalIntput, prim_name);
    for (const auto &item : input_args) {
      MS_EXCEPTION_IF_NULL(item);
    }

    auto x_dtype = input_args[kInputIndex0]->BuildType();
    auto window_dtype = input_args[kInputIndex1]->BuildType();

    auto x_tensor = x_dtype->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(x_tensor);
    MS_EXCEPTION_IF_NULL(x_tensor->element());
    TypeId x_tensor_id = x_tensor->element()->type_id();
    auto window_tensor = window_dtype->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(window_tensor);
    MS_EXCEPTION_IF_NULL(window_tensor->element());
    TypeId window_tensor_id = window_tensor->element()->type_id();

    const bool ret_complex = GetValue<bool>(primitive->GetAttr(kReturnComplex));
    const bool onesided = GetValue<bool>(primitive->GetAttr(kOnesided));

    (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, {kComplex64, kComplex128}, prim_name);
    if (ret_complex) {
      if (onesided) {
        MS_EXCEPTION(ValueError) << "Cannot have onesided output if window or input is complex";
      }
      (void)CheckAndConvertUtils::CheckTensorTypeValid("window", window_dtype,
                                                       {kFloat32, kFloat64, kComplex64, kComplex128}, prim_name);
    } else {
      (void)CheckAndConvertUtils::CheckTensorTypeValid("window", window_dtype, {kFloat32, kFloat64}, prim_name);
    }

    if (x_tensor_id == kNumberTypeComplex128 || window_tensor_id == kNumberTypeFloat64 ||
        window_tensor_id == kNumberTypeComplex128) {
      TensorTypePtr complex128_tensor_type = std::make_shared<TensorType>(kComplex128);
      TensorTypePtr float64_tensor_type = std::make_shared<TensorType>(kFloat64);
      return ret_complex ? complex128_tensor_type : float64_tensor_type;
    }
    TensorTypePtr complex64_tensor_type = std::make_shared<TensorType>(kComplex64);
    TensorTypePtr float32_tensor_type = std::make_shared<TensorType>(kFloat32);
    return ret_complex ? complex64_tensor_type : float32_tensor_type;
  }
};

int64_t ISTFT::get_n_fft() const {
  auto value_ptr = this->GetAttr(kNFft);
  return GetValue<int64_t>(value_ptr);
}

int64_t ISTFT::get_hop_length() const {
  auto value_ptr = this->GetAttr(kHopLength);
  return GetValue<int64_t>(value_ptr);
}

int64_t ISTFT::get_win_length() const {
  auto value_ptr = this->GetAttr(kWinLength);
  return GetValue<int64_t>(value_ptr);
}

bool ISTFT::get_center() const {
  auto value_ptr = this->GetAttr(kCenter);
  return GetValue<bool>(value_ptr);
}

bool ISTFT::get_normalized() const {
  auto value_ptr = this->GetAttr(kNormalized);
  return GetValue<bool>(value_ptr);
}

bool ISTFT::get_onesided() const {
  auto value_ptr = this->GetAttr(kOnesided);
  return GetValue<bool>(value_ptr);
}

bool ISTFT::get_return_complex() const {
  auto value_ptr = this->GetAttr(kReturnComplex);
  return GetValue<bool>(value_ptr);
}

REGISTER_PRIMITIVE_OP_INFER_IMPL(ISTFT, prim::kPrimISTFT, ISTFTInfer, false);
}  // namespace ops
}  // namespace mindspore
