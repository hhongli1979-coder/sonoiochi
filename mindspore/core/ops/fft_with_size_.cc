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
#include "ops/fft_with_size_.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr FFTWithSizeInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kDimNum = 2;
  const int64_t kSignalNum = 3;
  auto signal_ndim_attr = primitive->GetAttr("signal_ndim");
  auto onesided_attr = primitive->GetAttr("onesided");
  auto checked_signal_size_attr = primitive->GetAttr("checked_signal_size");
  auto real_attr = primitive->GetAttr("real");
  auto inverse_attr = primitive->GetAttr("inverse");
  auto signal_ndim = GetValue<int64_t>(signal_ndim_attr);
  auto onesided = GetValue<bool>(onesided_attr);
  auto checked_signal_size = GetValue<std::vector<int64_t>>(checked_signal_size_attr);
  auto real = GetValue<bool>(real_attr);
  auto inverse = GetValue<bool>(inverse_attr);
  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto x_shape = x_shape_map[kShape];
  auto y_shape = x_shape;
  if (signal_ndim > kSignalNum) {
    MS_EXCEPTION(ValueError) << "For FFTWithSize the signal_ndim should be less than or equal to 3,"
                             << " while signal_ndim is " << signal_ndim << ".";
  }
  if (x_shape.size() < LongToUlong(signal_ndim)) {
    MS_EXCEPTION(ValueError) << "For FFTWithSize x's dimension should be "
                                "greater than or equal to signal_ndim, "
                             << "x's dimension is " << x_shape.size() << ", signal_ndim is " << signal_ndim << ".";
  }
  if (real) {
    if (!inverse) {
      if (onesided) {
        y_shape.back() = x_shape.back() / kDimNum + 1;
      }
    } else {
      if (checked_signal_size.size() != 0 && checked_signal_size.size() != y_shape.size()) {
        MS_EXCEPTION(ValueError) << "For FFTWithSize invalid length of checked_signal_size:List["
                                 << checked_signal_size.size() << "], a valid length should be List[" << y_shape.size()
                                 << "].";
      }
      if (onesided) {
        if (checked_signal_size.empty()) {
          y_shape.back() = (y_shape.back() - 1) * kDimNum;
        } else {
          auto valid_size_even = y_shape;
          valid_size_even.back() = (y_shape.back() - 1) * kDimNum;
          auto valid_size_odd = valid_size_even;
          valid_size_odd.back() = valid_size_even.back() + 1;
          for (size_t i = 0; i < y_shape.size() - 1; i++) {
            if (checked_signal_size[i] != y_shape[i]) {
              MS_EXCEPTION(ValueError) << "For FFTWithSize invalid checked_signal_size: "
                                       << ToString(checked_signal_size) << ", a valid one should be "
                                       << ToString(valid_size_even) << ", or " << ToString(valid_size_odd) << ".";
            }
          }
          if (checked_signal_size.back() / kDimNum + 1 == y_shape.back()) {
            y_shape.back() = checked_signal_size.back();
          } else {
            MS_EXCEPTION(ValueError) << "For FFTWithSize invalid checked_signal_size: " << ToString(checked_signal_size)
                                     << ", a valid one should be " << ToString(valid_size_even) << ", or "
                                     << ToString(valid_size_odd) << ".";
          }
        }
      }
    }
  }
  return std::make_shared<abstract::Shape>(y_shape);
}

TypePtr FFTWithSizeInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto input_type = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, prim->name());
  auto real_attr = prim->GetAttr("real");
  auto inverse_attr = prim->GetAttr("inverse");
  if (inverse_attr == nullptr) {
    MS_EXCEPTION(ValueError) << "FFTWithSize is missing the inverse attr.";
  }
  if (real_attr == nullptr) {
    MS_EXCEPTION(ValueError) << "FFTWithSize is missing the real attr.";
  }
  auto real = GetValue<bool>(real_attr);
  auto inverse = GetValue<bool>(inverse_attr);
  auto out_type = input_type;
  if (real) {
    if (!inverse) {
      if (*(input_type->cast<TensorTypePtr>()->element()) == *(kFloat32)) {
        out_type->cast<TensorTypePtr>()->set_element(kComplex64);
      } else if (*(input_type->cast<TensorTypePtr>()->element()) == *(kFloat64)) {
        out_type->cast<TensorTypePtr>()->set_element(kComplex128);
      } else {
        MS_EXCEPTION(TypeError) << "For FFTWithSize RFFT requires float32 or float64 inputs, but got "
                                << *(input_type->cast<TensorTypePtr>()->element()) << ".";
      }
    } else {
      if (*(input_type->cast<TensorTypePtr>()->element()) == *(kComplex64)) {
        out_type->cast<TensorTypePtr>()->set_element(kFloat32);
      } else if (*(input_type->cast<TensorTypePtr>()->element()) == *(kComplex128)) {
        out_type->cast<TensorTypePtr>()->set_element(kFloat64);
      } else {
        MS_EXCEPTION(TypeError) << "For FFTWithSize IRFFT requires complex64 or complex128 inputs, but got "
                                << *(input_type->cast<TensorTypePtr>()->element()) << ".";
      }
    }
  } else {
    if (*(input_type->cast<TensorTypePtr>()->element()) == *(kFloat32) ||
        *(input_type->cast<TensorTypePtr>()->element()) == *(kFloat64)) {
      MS_EXCEPTION(TypeError) << "For FFTWithSize FFT/IFFT requires complex64 or complex128 inputs, but got "
                              << *(input_type->cast<TensorTypePtr>()->element()) << ".";
    }
  }
  return out_type;
}
}  // namespace

AbstractBasePtr FFTWithSizeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = FFTWithSizeInferType(primitive, input_args);
  auto infer_shape = FFTWithSizeInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_BASE_IMPL(FFTWithSize, PrimitiveC, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(FFTWithSize, prim::kPrimFFTWithSize, FFTWithSizeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
