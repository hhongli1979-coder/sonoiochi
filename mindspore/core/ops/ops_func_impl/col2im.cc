/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/col2im.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
template <typename T>
inline T DivRtn(T x, T y) {
  if (y == 0) {
    return 0;
  }
  T q = x / y;
  T r = x % y;
  if ((r != 0) && ((r < 0) != (y < 0))) {
    --q;
  }
  return q;
}

void Col2ImShapeCheck(const ShapeVector &x_shape, const ArrayValue<int64_t> &output_size,
                      const ArrayValue<int64_t> &kernel_size, const ArrayValue<int64_t> &dilation,
                      const ArrayValue<int64_t> &padding, const ArrayValue<int64_t> &strides) {
  const int64_t output_height = output_size[0];
  const int64_t output_width = output_size[1];

  const int64_t kernel_height = kernel_size[0];
  const int64_t kernel_width = kernel_size[1];

  const int64_t dilation_height = dilation[0];
  const int64_t dilation_width = dilation[1];

  const int64_t pad_height = padding[0];
  const int64_t pad_width = padding[1];

  const int64_t stride_height = strides[0];
  const int64_t stride_width = strides[1];

  const int64_t n_input_plane = x_shape[kInputIndex2];
  if (n_input_plane != (kernel_width * kernel_height)) {
    MS_EXCEPTION(ValueError) << "For Col2Im, expected size of input's dimension 2 to be divisible by the product of "
                                "kernel_size, but got input.size(2)="
                             << n_input_plane << " and kernel_size=(" << kernel_height << ", " << kernel_width << ").";
  }

  const int64_t input_length = x_shape[kInputIndex3];
  constexpr int64_t kInt64Number2 = 2;
  const int64_t n_blocks_height =
    DivRtn<int64_t>(output_height + kInt64Number2 * pad_height - dilation_height * (kernel_height - 1) - 1,
                    stride_height) +
    1;
  const int64_t n_blocks_width =
    DivRtn<int64_t>(output_width + kInt64Number2 * pad_width - dilation_width * (kernel_width - 1) - 1, stride_width) +
    1;
  if (input_length != (n_blocks_height * n_blocks_width)) {
    MS_EXCEPTION(ValueError) << "For 'Col2Im', size of input's 4th dimension must be equal to calculated number of "
                                "sliding blocks, but got input.size["
                             << kInputIndex3 << "]: " << input_length
                             << ", calculated number of sliding blocks: " << n_blocks_height * n_blocks_width
                             << ". Please refer to Mindspore official website API docs for details about how the "
                                "number of sliding blocks is calculated.";
  }
  if (n_blocks_height <= 0 || n_blocks_width <= 0) {
    MS_EXCEPTION(ValueError) << "For Col2Im, given output_size=(" << output_height << ", " << output_width
                             << "), kernel_size=(" << kernel_height << ", " << kernel_width << "), dilation=("
                             << dilation_height << ", " << dilation_width << "), padding=(" << pad_height << ", "
                             << pad_width << "), stride=(" << stride_height << ", " << stride_width
                             << "), calculated shape of the array of sliding blocks as (" << n_blocks_height << ", "
                             << n_blocks_width << "), which is too small (non-positive)";
  }
}
}  // namespace

BaseShapePtr Col2ImFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();

  auto output_size_value = input_args[kInputIndex1]->GetValue();
  auto output_size_array_opt = GetArrayValue<int64_t>(output_size_value);

  constexpr int64_t x_size = 4;

  // Input x is dynamic rank.
  if (MS_UNLIKELY(IsDynamicRank(x_shape))) {
    if (output_size_array_opt.has_value()) {
      auto output_size_array = output_size_array_opt.value();
      ShapeVector dyn_output{
        abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
        output_size_array.IsValueUnknown(0) ? abstract::Shape::kShapeDimAny : output_size_array[0],
        output_size_array.IsValueUnknown(1) ? abstract::Shape::kShapeDimAny : output_size_array[1]};
      return std::make_shared<abstract::Shape>(std::move(dyn_output));
    }
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(x_size, abstract::Shape::kShapeDimAny));
  }

  if (x_shape.size() != x_size) {
    MS_EXCEPTION(ValueError) << "For 'Col2Im', input 'x' must be a 4D Tensor, but got a " << x_shape.size()
                             << "-D Tensor.";
  }

  // Input output_size is ValueAny.
  if (MS_UNLIKELY(!output_size_array_opt.has_value())) {
    ShapeVector dyn_output{x_shape[0], x_shape[1], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  auto output_size_array = output_size_array_opt.value();

  auto kernel_size_value = input_args[kInputIndex2]->GetValue();
  auto dialtion_value = input_args[kInputIndex3]->GetValue();
  auto padding_value = input_args[kInputIndex4]->GetValue();
  auto stride_value = input_args[kInputIndex5]->GetValue();

  auto kernel_size_array_opt = GetArrayValue<int64_t>(kernel_size_value);
  auto dialtion_array_opt = GetArrayValue<int64_t>(dialtion_value);
  auto padding_array_opt = GetArrayValue<int64_t>(padding_value);
  auto stride_array_opt = GetArrayValue<int64_t>(stride_value);

  // If any of the above values is ValueAny, skip check and return a dynamic shape.
  if (output_size_array.HasUnknownValue() || !kernel_size_array_opt.has_value() || !dialtion_array_opt.has_value() ||
      !padding_array_opt.has_value() || !stride_array_opt.has_value()) {
    ShapeVector dyn_output{x_shape[0], x_shape[1]};
    for (size_t i = 0; i < output_size_array.size(); i++) {
      if (output_size_array.IsValueUnknown(i)) {
        dyn_output.push_back(abstract::Shape::kShapeDimAny);
      } else {
        dyn_output.push_back(output_size_array[i]);
      }
    }
    return std::make_shared<abstract::TensorShape>(std::move(dyn_output));
  }

  auto kernel_size_array = kernel_size_array_opt.value();
  auto dialtion_array = dialtion_array_opt.value();
  auto padding_array = padding_array_opt.value();
  auto stride_array = stride_array_opt.value();
  // All shape is static shape, so check output shape.
  if (!IsDynamicShape(x_shape) && !kernel_size_array.HasUnknownValue() && !dialtion_array.HasUnknownValue() &&
      !padding_array.HasUnknownValue() && !stride_array.HasUnknownValue()) {
    Col2ImShapeCheck(x_shape, output_size_array, kernel_size_array, dialtion_array, padding_array, stride_array);
  }
  ShapeVector y_shape = {x_shape[0], x_shape[1], output_size_array[0], output_size_array[1]};
  return std::make_shared<abstract::Shape>(y_shape);
}

TypePtr Col2ImFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto x_type = input_args[kIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type->Clone();
}

inline void CheckArgsSizeAndValue(const PrimitivePtr &primitive, const ArrayValue<int64_t> &arg_array,
                                  const std::string &arg_name) {
  // The value of arg must euqal to two.
  const size_t attr_size = 2;
  MS_CHECK_VALUE(arg_array.size() == attr_size,
                 CheckAndConvertUtils::FormatCheckIntegerMsg(arg_name, SizeToLong(arg_array.size()), kEqual,
                                                             SizeToLong(attr_size), primitive));

  // The value of arg must greater than zero.
  auto op_name = primitive->name();
  for (size_t i = 0; i < arg_array.size(); i++) {
    if (MS_UNLIKELY(arg_array[i] <= 0)) {
      MS_LOG(EXCEPTION) << "For '" << op_name << "', " << arg_name << "must be positive, but it's "
                        << arg_array.ToString() << ".";
    }
  }
}

int32_t Col2ImFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  int32_t check_status = OP_CHECK_SUCCESS;
  std::vector<std::string> arg_name{"x", "output_size", kKernelSize, kDilation, kPadding, kStride};
  // Check args valid.
  for (size_t i = 1; i < input_args.size(); i++) {
    auto arg_value = input_args[i]->GetValue();
    auto arg_array_opt = GetArrayValue<int64_t>(arg_value);
    if (MS_UNLIKELY(!arg_array_opt.has_value())) {
      check_status = OP_CHECK_RETRY;
    } else {
      const auto &arg_array = arg_array_opt.value();
      if (MS_UNLIKELY(arg_array.HasUnknownValue())) {
        check_status = OP_CHECK_RETRY;
      } else {
        CheckArgsSizeAndValue(primitive, arg_array, arg_name[i]);
      }
    }
  }
  return check_status;
}
}  // namespace ops
}  // namespace mindspore
