/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "ops/stft.h"
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr STFTInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  constexpr int64_t k2DInputDims = 2;
  constexpr int64_t k1DWindowDims = 1;
  constexpr int64_t k1DSignalInput = 1;
  constexpr int64_t k2DSignalInput = 2;
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input size", int64_t(input_args.size()), kEqual, k2DInputDims, op_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack())[kShape];
  (void)CheckAndConvertUtils::CheckInRange<int64_t>("x_rank", SizeToLong(x_shape.size()), kIncludeBoth,
                                                    {k1DSignalInput, k2DSignalInput}, op_name);
  int64_t len = x_shape.back();

  int64_t n_fft = GetValue<int64_t>(primitive->GetAttr(kNFft));
  (void)CheckAndConvertUtils::CheckInRange<int64_t>("n_fft", n_fft, kIncludeRight, {0, len}, op_name);

  int64_t hop_length = GetValue<int64_t>(primitive->GetAttr(kHopLength));
  (void)CheckAndConvertUtils::CheckInteger("hop_length", hop_length, kGreaterThan, 0, op_name);

  int64_t win_length = GetValue<int64_t>(primitive->GetAttr(kWinLength));
  (void)CheckAndConvertUtils::CheckInRange<int64_t>("win_length", win_length, kIncludeRight, {0, n_fft}, op_name);

  auto window_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShapeTrack())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("window_rank", SizeToLong(window_shape.size()), kEqual, k1DWindowDims,
                                           op_name);
  (void)CheckAndConvertUtils::CheckInteger("window_shape", window_shape[0], kEqual, win_length, op_name);

  std::vector<int64_t> out_shape = {};
  if (x_shape.size() == 2) {
    out_shape.emplace_back(x_shape[0]);
  }
  int64_t n_frames = 1 + (len - n_fft) / hop_length;
  int64_t fft_length = n_fft;
  bool onesided = GetValue<bool>(primitive->GetAttr(kOnesided));
  if (onesided) {
    fft_length = n_fft / 2 + 1;
  }
  out_shape.emplace_back(fft_length);
  out_shape.emplace_back(n_frames);
  bool return_complex = GetValue<bool>(primitive->GetAttr(kReturnComplex));
  if (!return_complex) {
    out_shape.emplace_back(2);
  }

  MS_LOG(DEBUG) << kNFft << ":" << GetValue<int64_t>(primitive->GetAttr(kNFft));
  MS_LOG(DEBUG) << kHopLength << ":" << GetValue<int64_t>(primitive->GetAttr(kHopLength));
  MS_LOG(DEBUG) << kWinLength << ":" << GetValue<int64_t>(primitive->GetAttr(kWinLength));
  MS_LOG(DEBUG) << kReturnComplex << ":" << GetValue<bool>(primitive->GetAttr(kReturnComplex));
  MS_LOG(DEBUG) << kOnesided << ":" << GetValue<bool>(primitive->GetAttr(kOnesided));

  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr STFTInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  constexpr int64_t k2DInputDims = 2;
  constexpr int64_t k1DSignalInput = 1;
  constexpr int64_t k2DSignalInput = 2;
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input size", int64_t(input_args.size()), kEqual, k2DInputDims, op_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_dtype = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_dtype);
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types, op_name);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack())[kShape];
  (void)CheckAndConvertUtils::CheckInRange<int64_t>("x_rank", SizeToLong(x_shape.size()), kIncludeBoth,
                                                    {k1DSignalInput, k2DSignalInput}, op_name);

  auto window_dtype = input_args[1]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("window", window_dtype, valid_types, op_name);
  auto window_tensor = window_dtype->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(window_tensor);
  MS_EXCEPTION_IF_NULL(window_tensor->element());
  TypeId window_tensor_id = window_tensor->element()->type_id();
  bool onesided = GetValue<bool>(primitive->GetAttr(kOnesided));
  if (window_tensor_id == kNumberTypeComplex64 || window_tensor_id == kNumberTypeComplex128) {
    if (onesided == true) {
      MS_EXCEPTION(ValueError) << "Cannot have onesided output if window or input is complex";
    }
  }

  auto x_tensor = x_dtype->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  MS_EXCEPTION_IF_NULL(x_tensor->element());
  TypeId x_tensor_id = x_tensor->element()->type_id();
  if (x_tensor_id == kNumberTypeComplex64 || x_tensor_id == kNumberTypeComplex128) {
    if (onesided == true) {
      MS_EXCEPTION(ValueError) << "Cannot have onesided output if window or input is complex";
    }
  }

  bool return_complex = GetValue<bool>(primitive->GetAttr(kReturnComplex));
  if (x_tensor_id == kNumberTypeFloat64 || x_tensor_id == kNumberTypeComplex128 ||
      window_tensor_id == kNumberTypeFloat64 || window_tensor_id == kNumberTypeComplex128) {
    return return_complex ? kComplex128 : kFloat64;
  }
  return return_complex ? kComplex64 : kFloat32;
}
}  // namespace

MIND_API_OPERATOR_IMPL(STFT, BaseOperator);
AbstractBasePtr STFTInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(STFTInferShape(primitive, input_args), STFTInferType(primitive, input_args));
}

REGISTER_PRIMITIVE_EVAL_IMPL(STFT, prim::kPrimSTFT, STFTInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
