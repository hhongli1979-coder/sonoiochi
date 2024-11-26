/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/convolution.h"
#include <string>
#include <set>
#include "utils/check_convert_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kConvolutionInputArgsSize = 9;
constexpr size_t kConvolutionInputDims = 4;
constexpr size_t kInputIdx = 0;
constexpr size_t kWightIdx = 1;
constexpr size_t kStrideIdx = 3;
constexpr size_t kPaddingIdx = 4;
constexpr size_t kDilationIdx = 5;
constexpr size_t kTransposedIdx = 6;
constexpr size_t kOutputPaddingIdx = 7;
constexpr size_t kGroupsIdx = 8;

int64_t GetOutputHW(const ShapeVector &input_shape, const ShapeVector &weight_shape, size_t shape_pos, size_t i,
                    const ArrayValue<int64_t> &stride, const ArrayValue<int64_t> &padding,
                    const ArrayValue<int64_t> &dilation, bool transposed, const ArrayValue<int64_t> &output_padding) {
  if (input_shape[shape_pos] == abstract::Shape::kShapeDimAny ||
      weight_shape[shape_pos] == abstract::Shape::kShapeDimAny || padding.IsValueUnknown(i) ||
      dilation.IsValueUnknown(i) || stride.IsValueUnknown(i)) {
    return abstract::Shape::kShapeDimAny;
  }

  if (!transposed) {
    return (input_shape[shape_pos] + 2 * padding[i] - dilation[i] * (weight_shape[shape_pos] - 1) - 1) / stride[i] + 1;
  } else {
    if (output_padding.IsValueUnknown(i)) {
      return abstract::Shape::kShapeDimAny;
    }

    return (input_shape[shape_pos] - 1) * stride[i] - 2 * padding[i] + dilation[i] * (weight_shape[shape_pos] - 1) +
           output_padding[i] + 1;
  }
}

inline void IndicesCheckPositiveVector(const string &arg_name, const ArrayValue<int64_t> &array,
                                       const string &prim_name, bool exclude_zeros) {
  for (size_t i = 0; i < array.size(); ++i) {
    if (exclude_zeros) {
      if (MS_UNLIKELY(array[i] <= 0)) {
        MS_EXCEPTION(ValueError) << "For " << prim_name << ", '" << arg_name << "' must be positive, but it's "
                                 << array.ToString() << ".";
      }
    } else {
      if (MS_UNLIKELY(array[i] < 0)) {
        MS_EXCEPTION(ValueError) << "For " << prim_name << ", '" << arg_name << "' must be not negetive, but it's "
                                 << array.ToString() << ".";
      }
    }
  }
}

void CheckRange(const std::string &arg_name, int64_t arg_value, int64_t up_bound, int64_t low_bound,
                const std::string &prim_name) {
  if (arg_value < low_bound || arg_value > up_bound) {
    MS_EXCEPTION(ValueError) << "For primitive[" << prim_name << "], the " << arg_name << " must be equal to ["
                             << low_bound << ", " << up_bound << "], but got " << arg_value << ".";
  }
}
}  // namespace

ShapeArray ConvolutionFuncImpl::InferDynamicRank(const ShapeVector &input_shape, const ShapeVector &weight_shape) const {
  if (!IsDynamicRank(weight_shape)) {
    auto weight_shape_size = SizeToLong(weight_shape.size());
    CheckRange("weight rank", weight_shape_size, 5, 3, "Convolution");
    auto output_shape = ShapeVector(weight_shape_size, abstract::Shape::kShapeDimAny);
    output_shape[1] = weight_shape[0];
    return {output_shape};
  }
  if (!IsDynamicRank(input_shape)) {
    auto output_shape = {input_shape[0], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                          abstract::Shape::kShapeDimAny};
    return {output_shape};
  }
  std::vector<int64_t> output_shape = {abstract::Shape::kShapeRankAny};
  return {output_shape};
}

ShapeArray ConvolutionFuncImpl::ConvNdInferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos,
                                                 const ShapeVector &input_shape,
                                                 const ShapeVector &weight_shape) const {
  int64_t input_rank = SizeToLong(input_shape.size());
  int64_t weight_rank = SizeToLong(weight_shape.size());
  bool is_batch = input_rank == weight_rank ? true : false;
  ShapeVector output_shape(input_rank, abstract::Shape::kShapeDimAny);
  if (is_batch) {
    output_shape[0] = input_shape[0];
    return ConvNdCommonInferShape(primitive, input_infos, input_shape, weight_shape, output_shape);
  } else {
    auto _input_shape = input_shape;
    _input_shape.insert(_input_shape.begin(), 1);
    output_shape.insert(output_shape.begin(), 1);
    auto real_shape_vector_array =
      ConvNdCommonInferShape(primitive, input_infos, _input_shape, weight_shape, output_shape);
    if (SizeToLong(real_shape_vector_array.size()) < 1) {
      MS_LOG(EXCEPTION) << "Infer shape array size is less zero from ConvNdCommonInferShape";
    }
    auto real_shape_vector = real_shape_vector_array[0];
    real_shape_vector.erase(real_shape_vector.begin());
    return {real_shape_vector};
  }
}

ShapeArray ConvolutionFuncImpl::ConvNdCommonInferShape(const PrimitivePtr &primitive,
                                                       const InferInfoPtrList &input_infos,
                                                       const ShapeVector &input_shape, const ShapeVector &weight_shape,
                                                       const ShapeVector &output_shpe) const {
  auto prim_name = primitive->name();
  auto nd_output_shape = output_shpe;
  auto &transposed_info_ptr = input_infos[kIndex6];
  auto transposed_opt = transposed_info_ptr->GetScalarValue<bool>();
  if (!transposed_opt.has_value()) {
    // 'Co/Ho/Wo' is unknown, if transposed is any value
    MS_LOG(DEBUG) << "transposed_opt has no value, output_shape:" << nd_output_shape;
    return {nd_output_shape};
  }

  auto transposed = transposed_opt.value();
  if (transposed) {
    auto &groups_info_ptr = input_infos[kIndex8];
    auto groups_opt = groups_info_ptr->GetScalarValue<int64_t>();
    if (groups_opt.has_value() && weight_shape[1] != abstract::Shape::kShapeDimAny) {
      nd_output_shape[1] = weight_shape[1] * groups_opt.value();
    }
  } else {
    nd_output_shape[1] = weight_shape[0];
  }

  auto stride_opt = input_infos[kIndex3]->GetArrayValue<int64_t>();
  auto padding_opt = input_infos[kIndex4]->GetArrayValue<int64_t>();
  auto dilation_opt = input_infos[kIndex5]->GetArrayValue<int64_t>();
  auto output_padding_opt = input_infos[kIndex7]->GetArrayValue<int64_t>();
  if (!stride_opt.has_value() || !padding_opt.has_value() || !dilation_opt.has_value() ||
      (transposed && !output_padding_opt.has_value())) {
    MS_LOG(DEBUG) << "stride has_value:" << stride_opt.has_value() << ", paddind has_value:" << padding_opt.has_value()
                  << ", dilation has_value:" << dilation_opt.has_value()
                  << ", output_padding has_value:" << output_padding_opt.has_value()
                  << ", output_shape:" << nd_output_shape;
    return {nd_output_shape};
  }

  const auto &stride = stride_opt.value();
  const auto &padding = padding_opt.value();
  const auto &dilation = dilation_opt.value();
  const auto &output_padding = output_padding_opt.value();

  if (!IsDynamic(input_shape) && !IsDynamic(weight_shape)) {
    abstract::CheckShapeAnyAndPositive(prim_name + " x_shape", input_shape);
    abstract::CheckShapeAnyAndPositive(prim_name + " w_shape", weight_shape);

    IndicesCheckPositiveVector("stride", stride, prim_name, true);
    IndicesCheckPositiveVector("padding", padding, prim_name, false);
    IndicesCheckPositiveVector("dilation", dilation, prim_name, true);
    IndicesCheckPositiveVector("output_padding", output_padding, prim_name, false);

    auto group_opt = input_infos[kIndex8]->GetScalarValue<int64_t>();
    int64_t groups = group_opt.value();
    (void)CheckAndConvertUtils::CheckInteger("groups", groups, kGreaterEqual, 1);
    auto out_channels = weight_shape[kIndex0];
    (void)CheckAndConvertUtils::CheckInteger("out_channels", out_channels, kGreaterEqual, groups);
    (void)CheckAndConvertUtils::CheckInteger("out_channels/groups", out_channels % groups, kEqual, 0);

    if (transposed) {
      (void)CheckAndConvertUtils::CheckInteger("in_channels", input_shape[kIndex1], kEqual, weight_shape[kIndex0]);
    } else {
      std::vector<int64_t> input_shape_with_padding;
      std::vector<int64_t> kernel_shape_with_dilation;

      auto in_channels = input_shape[kIndex1];
      (void)CheckAndConvertUtils::CheckInteger("in_channels/groups", in_channels / groups, kEqual,
                                               weight_shape[kIndex1]);
      int64_t input_rank = SizeToLong(input_shape.size());
      for (int64_t i = 2; i < input_rank; i++) {
        input_shape_with_padding.push_back(input_shape[i] + 2 * padding[i - 2]);
        kernel_shape_with_dilation.push_back(dilation[i - 2] * (weight_shape[i] - 1) + 1);
        if (input_shape_with_padding.back() < kernel_shape_with_dilation.back()) {
          MS_EXCEPTION(ValueError) << "Kernel size: " << kernel_shape_with_dilation
                                   << " can't be greater than actual input size:" << input_shape_with_padding;
        }
      }
    }
  }

  auto feature_len = SizeToLong(nd_output_shape.size()) - 2;
  for (int i = 0; i < feature_len; i++) {
    nd_output_shape[i + 2] =
      GetOutputHW(input_shape, weight_shape, i + 2, i, stride, padding, dilation, transposed, output_padding);
  }
  return {nd_output_shape};
}

ShapeArray ConvolutionFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  if (input_infos.size() != kConvolutionInputArgsSize) {
    MS_LOG(EXCEPTION) << "input args size should be  " << kConvolutionInputArgsSize << ", but got "
                      << input_infos.size();
  }

  auto &input_tensor = input_infos[kIndex0];
  auto &weight_tensor = input_infos[kIndex1];
  auto input_shape = input_tensor->GetShape();
  auto weight_shape = weight_tensor->GetShape();

  if (IsDynamicRank(input_shape) || IsDynamicRank(weight_shape)) {
    return InferDynamicRank(input_shape, weight_shape);
  }

  int64_t weight_rank = SizeToLong(weight_shape.size());
  int64_t conv_dim = weight_rank - 2;
  if (conv_dim == 1 || conv_dim == 2 || conv_dim == 3) {
    return ConvNdInferShape(primitive, input_infos, input_shape, weight_shape);
  } else {
    MS_LOG(EXCEPTION) << "The weight size is 2, 3, or 4.";
  }
}

std::vector<TypeId> ConvolutionFuncImpl::InferType(const PrimitivePtr &primitive,
                                                   const InferInfoPtrList &input_infos) const {
  return {input_infos[kIndex0]->GetType()};
}
}  // namespace ops
}  // namespace mindspore
