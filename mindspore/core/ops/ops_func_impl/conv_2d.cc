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

#include "ops/ops_func_impl/conv_2d.h"

#include <algorithm>
#include <vector>
#include <set>
#include <map>
#include <optional>
#include <string>
#include "abstract/dshape.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
constexpr size_t kConv2dInputNum = 12;
constexpr size_t kConv2dShapeSize = 4;
constexpr size_t kShapeSizeWithoutNc = 2;

void Conv2DPadFunction(std::vector<int64_t> *output_hw, std::vector<int64_t> *pad_list, const int64_t x_h,
                       const int64_t x_w, const ArrayValue<int64_t> &kernel, const ArrayValue<int64_t> &stride,
                       const ArrayValue<int64_t> &dilation, const int64_t &pad_mode, const ArrayValue<int64_t> &padding,
                       const bool is_min_shape = false) {
  MS_EXCEPTION_IF_NULL(pad_list);
  if (pad_mode == PadMode::VALID) {
    int64_t out_h = -1;
    int64_t out_w = -1;
    if (x_h != abstract::Shape::kShapeDimAny) {
      out_h =
        static_cast<int64_t>(std::ceil(((x_h * 1.0) - static_cast<float>(dilation[0] * (kernel[0] - 1))) / stride[0]));
      if (is_min_shape && out_h < 1) {
        out_h = 1L;
      }
    }
    if (x_w != abstract::Shape::kShapeDimAny) {
      out_w =
        static_cast<int64_t>(std::ceil(((x_w * 1.0) - static_cast<float>(dilation[1] * (kernel[1] - 1))) / stride[1]));
      if (is_min_shape && out_w < 1) {
        out_w = 1L;
      }
    }
    output_hw->push_back(out_h);
    output_hw->push_back(out_w);
    constexpr size_t pad_size = 4;
    (void)pad_list->insert(pad_list->begin(), pad_size, 0);
  } else if (pad_mode == PadMode::SAME) {
    if (x_h == abstract::Shape::kShapeDimAny) {
      output_hw->push_back(abstract::Shape::kShapeDimAny);
      pad_list->push_back(abstract::Shape::kShapeDimAny);
      pad_list->push_back(abstract::Shape::kShapeDimAny);
    } else {
      output_hw->push_back(static_cast<int64_t>(std::ceil((x_h * 1.0) / stride[0])));
      int64_t pad_needed_h = (output_hw->at(0) - 1) * stride[0] + dilation[0] * (kernel[0] - 1) + 1 - x_h;
      pad_needed_h = std::max(int64_t(0), pad_needed_h);
      pad_list->push_back(static_cast<int64_t>(std::floor(pad_needed_h / 2)));
      pad_list->push_back(pad_needed_h - pad_list->at(0));
    }

    if (x_w == abstract::Shape::kShapeDimAny) {
      output_hw->push_back(abstract::Shape::kShapeDimAny);
      pad_list->push_back(abstract::Shape::kShapeDimAny);
      pad_list->push_back(abstract::Shape::kShapeDimAny);
    } else {
      output_hw->push_back(static_cast<int64_t>(std::ceil((x_w * 1.0) / stride[1])));
      int64_t pad_needed_w = (output_hw->at(1) - 1) * stride[1] + dilation[1] * (kernel[1] - 1) + 1 - x_w;
      pad_needed_w = std::max(int64_t(0), pad_needed_w);
      pad_list->push_back(static_cast<int64_t>(std::floor(pad_needed_w / 2)));
      pad_list->push_back(pad_needed_w - pad_list->at(kInputIndex2));
    }
  } else if (pad_mode == PadMode::PAD) {
    for (size_t i = 0; i < padding.size(); i++) {
      pad_list->push_back(padding[i]);
    }
    int64_t out_h = -1;
    int64_t out_w = -1;
    if (x_h != abstract::Shape::kShapeDimAny) {
      out_h = static_cast<int64_t>(std::floor(1 + ((x_h * 1.0) + padding[0] + padding[1] - kernel[0] -
                                                   static_cast<float>((kernel[0] - 1) * (dilation[0] - 1))) /
                                                    stride[0]));
      if (is_min_shape && out_h < 1) {
        out_h = 1L;
      }
    }
    if (x_w != abstract::Shape::kShapeDimAny) {
      out_w =
        static_cast<int64_t>(std::floor(1 + ((x_w * 1.0) + padding[kInputIndex2] + padding[kInputIndex3] - kernel[1] -
                                             static_cast<float>((kernel[1] - 1) * (dilation[1] - 1))) /
                                              stride[1]));
      if (is_min_shape && out_w < 1) {
        out_w = 1L;
      }
    }
    output_hw->push_back(out_h);
    output_hw->push_back(out_w);
  }
}

bool CheckConv2dShape(const std::string &prim_name, const std::vector<AbstractBasePtr> &input_args,
                      const std::vector<int64_t> &x_shape, const std::vector<int64_t> &w_shape,
                      const ArrayValue<int64_t> &kernel_size, const ArrayValue<int64_t> &padding, int64_t pad_mode,
                      uint64_t w_axis, uint64_t h_axis) {
  if ((w_shape[h_axis] != abstract::Shape::kShapeDimAny) && (w_shape[h_axis] != kernel_size[0])) {
    MS_LOG(EXCEPTION) << "For '" << prim_name << "', 'w_shape[" << h_axis
                      << "]' must be equal to 'kernel_size[0]', but got 'w_shape[" << h_axis
                      << "]': " << w_shape[h_axis] << ", 'kernel_size[0]': " << kernel_size[0] << ".";
  }
  if ((w_shape[w_axis] != abstract::Shape::kShapeDimAny) && (w_shape[w_axis] != kernel_size[1])) {
    MS_LOG(EXCEPTION) << "For '" << prim_name << "', 'w_shape[" << w_axis
                      << "]' must be equal to 'kernel_size[1]', but got 'w_shape[" << w_axis
                      << "]': " << w_shape[w_axis] << ", 'kernel_size[1]': " << kernel_size[1] << ".";
  }
  if (w_shape[w_axis] != abstract::Shape::kShapeDimAny && x_shape[h_axis] != abstract::Shape::kShapeDimAny &&
      x_shape[w_axis] != abstract::Shape::kShapeDimAny && pad_mode != PadMode::SAME) {
    int64_t input_height = x_shape[h_axis];
    int64_t input_width = x_shape[w_axis];
    if (pad_mode == PadMode::PAD) {
      input_width += padding[kIndex2] + padding[kIndex3];
      input_height += padding[kIndex0] + padding[kIndex1];
    }
    if (input_height < w_shape[h_axis] || input_width < w_shape[w_axis]) {
      return false;
    }
  }
  return true;
}

void CheckShapeAnyAndPositive(const std::string &op, const ShapeVector &shape) {
  for (size_t i = 0; i < shape.size(); ++i) {
    if ((shape[i] < 0) && (shape[i] != abstract::Shape::kShapeDimAny)) {
      MS_EXCEPTION(ValueError) << "For '" << op << "',  shape element [" << i
                               << "] must be positive integer or -1, but got: " << shape[i] << ".";
    }
  }
}

void CheckGroups(const ValuePtr &group_value, const ShapeVector &x_shape, const ShapeVector &w_shape, uint64_t c_axis,
                 uint64_t n_axis) {
  auto group_opt = GetScalarValue<int64_t>(group_value);
  if (!group_opt.has_value()) {
    MS_LOG(EXCEPTION) << "For 'Conv2D', group has no value.";
  }

  int64_t group = group_opt.value();
  if ((x_shape[c_axis] != abstract::Shape::kShapeDimAny) && (w_shape[n_axis] != abstract::Shape::kShapeDimAny) &&
      (w_shape[c_axis] != abstract::Shape::kShapeDimAny)) {
    if (x_shape[c_axis] % group != 0 || w_shape[n_axis] % group != 0) {
      MS_EXCEPTION(ValueError)
        << "The argument 'groups' should be divisible by 'in_channel' and 'out_channel', but got group:" << group
        << ", in_channel:" << x_shape[c_axis] << ",  out_channel:" << w_shape[c_axis] << ".";
    }

    if ((x_shape[c_axis] / group) != w_shape[c_axis]) {
      MS_LOG(EXCEPTION) << "For 'Conv2D', 'C_in' of input 'x' shape divide by parameter 'group' must be "
                           "equal to 'C_in' of input 'weight' shape: "
                        << w_shape[c_axis] << ", but got 'C_in' of input 'x' shape: " << x_shape[c_axis]
                        << ", and 'group': " << group << ".";
    }
  }
}

void CheckBias(const std::vector<AbstractBasePtr> &input_args, const auto &w_shape, int64_t *out_channel) {
  if (!input_args[kInputIndex2]->GetType()->isa<TypeNone>()) {
    auto bias_shape = input_args[kIndex2]->GetShape()->GetShapeVector();
    if (!IsDynamic(bias_shape)) {
      if (*out_channel == abstract::Shape::kShapeDimAny) {
        *out_channel = bias_shape[0];
      } else if (*out_channel != bias_shape[0]) {
        MS_EXCEPTION(ValueError) << "bias shape is invalid, bias_shape:" << bias_shape << ", weight shape:" << w_shape;
      }
    }
  }
}

template <typename T1, typename T2>
bool CheckInputValue(const std::optional<T1> &kernel_size, const std::optional<T1> &stride,
                     const std::optional<T1> &dilation, const std::optional<T2> &out_channel,
                     const std::optional<T2> &data_format) {
  if (kernel_size.has_value() && stride.has_value() && dilation.has_value() && out_channel.has_value() &&
      data_format.has_value()) {
    return true;
  }
  return false;
}

void SetPaddingAttrWhenDynamic(const PrimitivePtr &primitive, const ArrayValue<int64_t> &padding, int64_t pad_mode) {
  std::vector<int64_t> pad_list;
  if (pad_mode == PadMode::SAME) {
    pad_list = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                abstract::Shape::kShapeDimAny};
  } else if (pad_mode == PadMode::VALID) {
    pad_list = {0, 0, 0, 0};
  } else if (pad_mode == PadMode::PAD) {
    pad_list = padding.ToVector();
  }
  primitive->set_attr("pad_list", MakeValue(pad_list));
}

BaseShapePtr Conv2DFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  (void)CheckAndConvertUtils::CheckInteger("input_args size", SizeToLong(input_args.size()), kEqual, kConv2dInputNum,
                                           prim_name);

  auto x_shape_ptr = input_args[kIndex0]->GetShape();
  auto w_shape_ptr = input_args[kIndex1]->GetShape();
  const auto &x_shape = x_shape_ptr->GetShapeVector();
  const auto &w_shape = w_shape_ptr->GetShapeVector();

  auto out_channel_value = input_args[kInputIndex3]->GetValue();
  auto kernel_size_value = input_args[kInputIndex4]->GetValue();
  auto pad_mode_value = input_args[kInputIndex6]->GetValue();
  auto padding_value = input_args[kInputIndex7]->GetValue();
  auto stride_value = input_args[kInputIndex8]->GetValue();
  auto dilation_value = input_args[kInputIndex9]->GetValue();
  auto group_value = input_args[kInputIndex10]->GetValue();
  auto data_format_value = input_args[kInputIndex11]->GetValue();

  auto pad_mode_opt = GetScalarValue<int64_t>(pad_mode_value);
  auto padding_opt = GetArrayValue<int64_t>(padding_value);
  if (!pad_mode_opt.has_value() || !padding_opt.has_value()) {
    MS_LOG(EXCEPTION) << "pad_mode_opt has no value or padding_opt has no value, pad_mode_opt.has_value():"
                      << pad_mode_opt.has_value() << ", padding_opt.has_value():" << padding_opt.has_value();
  }

  int64_t pad_mode = pad_mode_opt.value();
  auto padding = padding_opt.value();
  ShapeVector output_shape;
  if (IsDynamicRank(x_shape) || IsDynamicRank(w_shape)) {
    SetPaddingAttrWhenDynamic(primitive, padding, pad_mode);
    output_shape = {abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(output_shape);
  }

  (void)CheckAndConvertUtils::CheckInteger("x shape size", SizeToLong(x_shape.size()), kEqual, kConv2dShapeSize,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("w shape size", SizeToLong(w_shape.size()), kEqual, kConv2dShapeSize,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("padding size", SizeToLong(padding.size()), kEqual, kConv2dShapeSize,
                                           prim_name);
  CheckShapeAnyAndPositive(prim_name + " x_shape", x_shape);
  CheckShapeAnyAndPositive(prim_name + " w_shape", w_shape);

  const uint64_t n_axis = 0;
  output_shape = {x_shape[n_axis], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                  abstract::Shape::kShapeDimAny};
  auto out_channel_opt = GetScalarValue<int64_t>(out_channel_value);
  auto data_format_opt = GetScalarValue<int64_t>(data_format_value);
  auto kernel_size_opt = GetArrayValue<int64_t>(kernel_size_value);
  auto stride_opt = GetArrayValue<int64_t>(stride_value);
  auto dilation_opt = GetArrayValue<int64_t>(dilation_value);
  if (!CheckInputValue(kernel_size_opt, stride_opt, dilation_opt, out_channel_opt, data_format_opt)) {
    SetPaddingAttrWhenDynamic(primitive, padding, pad_mode);
    return std::make_shared<abstract::Shape>(output_shape);
  }

  int64_t data_format = data_format_opt.value();
  uint64_t c_axis = data_format == static_cast<int64_t>(Format::NHWC) ? 3 : 1;
  uint64_t h_axis = data_format == static_cast<int64_t>(Format::NHWC) ? 1 : 2;
  uint64_t w_axis = data_format == static_cast<int64_t>(Format::NHWC) ? 2 : 3;

  int64_t out_channel = out_channel_opt.value();
  if (w_shape[n_axis] == abstract::Shape::kShapeDimAny) {
    out_channel = w_shape[n_axis];
  } else {
    if (w_shape[n_axis] != out_channel) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', 'w_shape[" << n_axis
                               << "]' must be equal to 'out_channel', but got 'w_shape[" << n_axis
                               << "]': " << w_shape[n_axis] << ", 'out_channel': " << out_channel << ".";
    }
  }

  CheckGroups(group_value, x_shape, w_shape, c_axis, n_axis);
  auto kernel_size = kernel_size_opt.value();
  auto stride = stride_opt.value();
  auto dilation = dilation_opt.value();
  (void)CheckAndConvertUtils::CheckInteger("kernel_size size", SizeToLong(kernel_size.size()), kEqual,
                                           kShapeSizeWithoutNc, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("stride size", SizeToLong(stride.size()), kEqual, kShapeSizeWithoutNc,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dilation size", SizeToLong(dilation.size()), kEqual, kShapeSizeWithoutNc,
                                           prim_name);

  if (!CheckConv2dShape(prim_name, input_args, x_shape, w_shape, kernel_size, padding, pad_mode, w_axis, h_axis)) {
    MS_EXCEPTION(ValueError) << "For 'Conv2d', input shape's h and w after padding must be greater than or equal to "
                                "kernel_size's h and w respectively.";
  }
  std::vector<int64_t> output_hw;
  std::vector<int64_t> pad_list;
  Conv2DPadFunction(&output_hw, &pad_list, x_shape[h_axis], x_shape[w_axis], kernel_size, stride, dilation, pad_mode,
                    padding);
  // Pad_list attr is stil need in ge, pad_list will be calculated when resize when the mode is pynative.
  primitive->set_attr("pad_list", MakeValue(pad_list));
  CheckBias(input_args, w_shape, &out_channel);

  output_shape = (data_format == static_cast<int64_t>(Format::NHWC))
                   ? ShapeVector{x_shape[n_axis], output_hw[0], output_hw[1], out_channel}
                   : ShapeVector{x_shape[n_axis], out_channel, output_hw[0], output_hw[1]};
  CheckShapeAnyAndPositive(prim_name + " output_shape", output_shape);
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr Conv2DFuncImpl::InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const {
  const std::set<TypePtr> valid_types = {kInt8, kInt32, kInt64, kFloat16, kFloat32, kBFloat16};
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[0]->GetType());
  (void)types.emplace("w", input_args[1]->GetType());
  auto bias_type = input_args[kInputIndex2]->GetType();
  if (!bias_type->isa<TypeNone>()) {
    (void)types.emplace("bias", bias_type);
  }
  auto out_type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  if (out_type->type_id() == TypeId::kNumberTypeInt8) {
    out_type = kInt32;
  }

  return std::make_shared<TensorType>(out_type);
}
}  // namespace ops
}  // namespace mindspore
