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

#include "ops/grad/conv3d_backprop_input.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <iostream>
#include <vector>
#include <map>

#include "ops/op_utils.h"
#include "ir/dtype/tensor_type.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

using mindspore::abstract::Shape;
namespace mindspore {
namespace ops {
namespace {
void CheckShapeAnyAndPositive(const std::string &op, const ShapeVector &shape) {
  for (size_t i = 0; i < shape.size(); ++i) {
    if ((shape[i] < 0) && (shape[i] != Shape::SHP_ANY)) {
      MS_EXCEPTION(ValueError) << "For '" << op << "',  shape element [" << i
                               << "] must be positive integer or -1, but got: " << shape[i] << ".";
    }
  }
}

// void CheckShapeAllPositive(const std::string &op, const ShapeVector &shape) {
//   for (size_t i = 0; i < shape.size(); ++i) {
//     if (shape[i] < 0) {
//       MS_LOG(EXCEPTION) << "For '" << op << "',  shape element [" << i
//                         << "] must be positive integer, but got: " << shape[i] << ".";
//     }
//   }
// }

int64_t CheckAttrPositiveInt64(const std::string &op, const ValuePtr &attr, const std::string &attr_name) {
  MS_EXCEPTION_IF_NULL(attr);
  auto attr_value = attr->cast<Int64ImmPtr>();
  MS_EXCEPTION_IF_NULL(attr_value);
  int64_t attr_val = attr_value->value();
  if (attr_val <= 0) {
    MS_LOG(EXCEPTION) << "For '" << op << "', '" << attr_name << "' should be greater than 0, but got: " << attr_val
                      << ".";
  }
  return attr_val;
}

std::vector<int64_t> CheckAttrIntOrTuple(const ValuePtr &attr, const size_t start_idx, const size_t num_element) {
  std::vector<int64_t> result;
  MS_EXCEPTION_IF_NULL(attr);
  if (attr->isa<ValueTuple>()) {
    std::vector<ValuePtr> attr_vec = attr->cast<ValueTuplePtr>()->value();
    auto it_start = attr_vec.begin() + SizeToLong(start_idx);
    (void)std::transform(it_start, it_start + SizeToLong(num_element), std::back_inserter(result),
                         [](const ValuePtr &e) -> int64_t { return GetValue<int64_t>(e); });
  } else {
    int64_t attr_val = attr->cast<Int64ImmPtr>()->value();
    (void)result.insert(result.begin(), num_element, attr_val);
  }
  return result;
}
// pad function
void Conv3DBackpropInputPadFunction(std::vector<int64_t> *output_dhw, std::vector<int64_t> *pad_list, const int64_t x_d,
                                    const int64_t x_h, const int64_t x_w, const std::vector<int64_t> &kernel,
                                    const std::vector<int64_t> &stride, const std::vector<int64_t> &dilation,
                                    const int64_t &pad_mode, const std::vector<int64_t> &padding,
                                    const bool is_min_shape = false) {
  std::vector<int64_t> x_dhw{x_d, x_h, x_w};
  if (pad_mode == PadMode::VALID) {
    std::vector<int64_t> out_dhw{-1, -1, -1};
    for (size_t i = 0; i < x_dhw.size(); i++) {
      if (x_dhw[i] != Shape::SHP_ANY) {
        out_dhw[i] = static_cast<int64_t>(
          std::ceil(((x_dhw[i] * 1.0) - static_cast<float>(dilation[i] * (kernel[i] - 1))) / stride[i]));
        if (is_min_shape && out_dhw[i] < 1) {
          out_dhw[i] = 1L;
        }
      }
      output_dhw->push_back(out_dhw[i]);
    }
    constexpr size_t pad_size = 6;
    (void)pad_list->insert(pad_list->begin(), pad_size, 0);
  } else if (pad_mode == PadMode::SAME) {
    for (size_t i = 0; i < x_dhw.size(); i++) {
      if (x_dhw[i] == Shape::SHP_ANY) {
        output_dhw->push_back(Shape::SHP_ANY);
        pad_list->push_back(Shape::SHP_ANY);
        pad_list->push_back(Shape::SHP_ANY);
      } else {
        output_dhw->push_back(static_cast<int64_t>(std::ceil((x_dhw[i] * 1.0) / stride[i])));
        int64_t pad_needed = (output_dhw->at(i) - 1) * stride[i] + dilation[i] * (kernel[i] - 1) + 1 - x_dhw[i];
        pad_needed = std::max((int64_t)0, pad_needed);
        int64_t pad_process = std::floor(pad_needed / 2);
        pad_list->push_back(pad_process);
        pad_list->push_back(pad_needed - pad_process);
      }
    }
  } else if (pad_mode == PadMode::PAD) {
    (void)pad_list->insert(pad_list->begin(), padding.begin(), padding.end());
    std::vector<int64_t> out_dhw{-1, -1, -1};
    for (size_t i = 0; i < x_dhw.size(); i++) {
      if (x_dhw[i] != Shape::SHP_ANY) {
        out_dhw[i] =
          static_cast<int64_t>(std::floor(1 + ((x_dhw[i] * 1.0) + pad_list->at(i * 2) + pad_list->at(i * 2 + 1) -
                                               kernel[i] - static_cast<float>((kernel[i] - 1) * (dilation[i] - 1))) /
                                                stride[i]));
        if (is_min_shape && out_dhw[i] < 1) {
          out_dhw[i] = 1L;
        }
      }
      output_dhw->push_back(out_dhw[i]);
    }
  }
}

// infer shape
abstract::ShapePtr Conv3DBackpropInputInferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto w_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  auto out_backprop_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape());
  auto w_shape = w_shape_map[kShape];
  auto out_backprop_shape = out_backprop_shape_map[kShape];
  std::vector<int64_t> x_shape;

  constexpr size_t kernel_size_num = 3;
  constexpr size_t stride_num = 3;
  constexpr size_t dilation_num = 3;
  constexpr size_t padding_num = 6;
  constexpr size_t start_index = 2;
  std::vector<int64_t> kernel_size = CheckAttrIntOrTuple(primitive->GetAttr("kernel_size"), 0, kernel_size_num);
  std::vector<int64_t> stride = CheckAttrIntOrTuple(primitive->GetAttr("strides"), start_index, stride_num);
  std::vector<int64_t> dilation = CheckAttrIntOrTuple(primitive->GetAttr("dilations"), start_index, dilation_num);
  std::vector<int64_t> padding = CheckAttrIntOrTuple(primitive->GetAttr("pad"), 0, padding_num);
  int64_t pad_mode;
  CheckAndConvertUtils::GetPadModEnumValue(primitive->GetAttr("pad_mode"), &pad_mode);

  if (pad_mode == SAME) {
    x_shape.push_back(out_backprop_shape[0]);
    x_shape.push_back(w_shape[1]);
    x_shape.push_back(out_backprop_shape[2]);
    x_shape.push_back(out_backprop_shape[3]);
    x_shape.push_back(out_backprop_shape[4]);
  } else if (pad_mode == VALID) {
    x_shape.push_back(out_backprop_shape[0]);
    x_shape.push_back(w_shape[1]);
    int64_t d_in = (out_backprop_shape[2] - 1) * stride[0] + w_shape[2] + (w_shape[2] - 1) * (dilation[0] - 1);
    x_shape.push_back(d_in);
    int64_t h_in = (out_backprop_shape[3] - 1) * stride[1] + w_shape[3] + (w_shape[3] - 1) * (dilation[1] - 1);
    x_shape.push_back(h_in);
    int64_t w_in = (out_backprop_shape[4] - 1) * stride[2] + w_shape[4] + (w_shape[4] - 1) * (dilation[2] - 1);
    x_shape.push_back(w_in);
  }

  const int64_t shape_size = 5;
  (void)CheckAndConvertUtils::CheckInteger("w shape size", SizeToLong(w_shape.size()), kEqual, shape_size, prim_name);

  (void)CheckAndConvertUtils::CheckInteger("out_backprop shape size", SizeToLong(out_backprop_shape.size()), kEqual,
                                           shape_size, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("x shape size", x_shape.size(), kEqual, shape_size, prim_name);

  CheckShapeAnyAndPositive(prim_name + " w_shape", w_shape);
  CheckShapeAnyAndPositive(prim_name + " out_backprop_shape", out_backprop_shape);
  CheckShapeAnyAndPositive(prim_name + " x_shape", x_shape);

  const uint64_t n_axis = 0;
  uint64_t c_axis = 1;
  uint64_t d_axis = 2;
  uint64_t h_axis = 3;
  uint64_t w_axis = 4;
  int64_t group = CheckAttrPositiveInt64(prim_name, primitive->GetAttr("group"), "group");
  if ((x_shape[c_axis] != Shape::SHP_ANY) && (w_shape[c_axis] != Shape::SHP_ANY) &&
      ((x_shape[c_axis] / group) != w_shape[c_axis])) {
    MS_LOG(EXCEPTION) << "For '" << prim_name
                      << "', 'C_in' of input 'x' shape divide by parameter 'group' must be "
                         "equal to 'C_in' of input 'weight' shape: "
                      << w_shape[c_axis] << ", but got 'C_in' of input 'x' shape: " << x_shape[c_axis]
                      << ", and 'group': " << group << ".";
  }
  int64_t out_channel = CheckAttrPositiveInt64(prim_name, primitive->GetAttr("out_channel"), "out_channel");
  if ((w_shape[n_axis] != Shape::SHP_ANY) && (w_shape[n_axis] != out_channel)) {
    MS_LOG(EXCEPTION) << "For '" << prim_name << "', 'w_shape[" << n_axis
                      << "]' must be equal to 'out_channel', but got 'w_shape[" << n_axis << "]': " << w_shape[n_axis]
                      << ", 'out_channel': " << out_channel << ".";
  }

  if ((w_shape[d_axis] != Shape::SHP_ANY) && (w_shape[d_axis] != kernel_size[0])) {
    MS_EXCEPTION(ValueError) << "weight height = " << w_shape[d_axis]
                             << ", must be equal to kernel_size[0]: " << kernel_size[0];
  }
  if ((w_shape[h_axis] != Shape::SHP_ANY) && (w_shape[h_axis] != kernel_size[1])) {
    MS_EXCEPTION(ValueError) << "weight height = " << w_shape[h_axis]
                             << ", must be equal to kernel_size[1]: " << kernel_size[1];
  }
  if ((w_shape[w_axis] != Shape::SHP_ANY) && (w_shape[w_axis] != kernel_size[2])) {
    MS_EXCEPTION(ValueError) << "weight width = " << w_shape[w_axis]
                             << ", must be equal to kernel_size[2]: " << kernel_size[2];
  }

  std::vector<int64_t> out_backprop_dhw;
  std::vector<int64_t> pad_list;
  Conv3DBackpropInputPadFunction(&out_backprop_dhw, &pad_list, x_shape[d_axis], x_shape[h_axis], x_shape[w_axis],
                                 kernel_size, stride, dilation, pad_mode, padding);
  std::vector<ValuePtr> pad_list_val = {MakeValue(pad_list[0]), MakeValue(pad_list[1]), MakeValue(pad_list[2]),
                                        MakeValue(pad_list[3]), MakeValue(pad_list[4]), MakeValue(pad_list[5])};
  int64_t filter_d = (kernel_size[0] - 1) * dilation[0] + 1;
  int64_t filter_h = (kernel_size[1] - 1) * dilation[1] + 1;
  int64_t filter_w = (kernel_size[2] - 1) * dilation[2] + 1;

  (void)CheckAndConvertUtils::CheckInteger("pad_d", pad_list[0], kLessThan, filter_d, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("pad_d", pad_list[1], kLessThan, filter_d, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("pad_h", pad_list[2], kLessThan, filter_h, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("pad_h", pad_list[3], kLessThan, filter_h, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("pad_w", pad_list[4], kLessThan, filter_w, primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("pad_w", pad_list[5], kLessThan, filter_w, primitive->name());

  primitive->set_attr("pad_list", MakeValue(pad_list_val));
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr Conv3DBackpropInputInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  auto out_type = CheckAndConvertUtils::CheckTypeValid("w", input_args[0]->BuildType(), valid_types, prim->name());
  return out_type;
}
}  // namespace

AbstractBasePtr Conv3DBackpropInputInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("Conv3DBackpropInput infer", SizeToLong(input_args.size()), kGreaterEqual,
                                           input_num, primitive->name());
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  std::map<std::string, TypePtr> types;
  (void)types.emplace("filter", input_args[0]->BuildType());
  (void)types.emplace("out_backprop", input_args[1]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, primitive->name());
  return abstract::MakeAbstract(Conv3DBackpropInputInferShape(primitive, input_args),
                                Conv3DBackpropInputInferType(primitive, input_args));
}

MIND_API_OPERATOR_IMPL(Conv3DBackpropInput, BaseOperator);
void Conv3DBackpropInput::Init(int64_t out_channel, const std::vector<int64_t> &kernel_size, int64_t mode,
                               const PadMode &pad_mode, const std::vector<int64_t> &pad,
                               const std::vector<int64_t> &stride, const std::vector<int64_t> &dilation, int64_t group,
                               const Format &format) {
  set_kernel_size(kernel_size);
  set_strides(stride);
  set_dilations(dilation);
  set_pad(pad);
  set_pad_mode(pad_mode);
  set_mode(mode);
  set_out_channel(out_channel);
  set_group(group);
  set_format(format);
}

void Conv3DBackpropInput::set_kernel_size(const std::vector<int64_t> &kernel_size) {
  (void)AddAttr(kKernelSize,
                api::MakeValue(CheckAndConvertUtils::CheckPositiveVector(kKernelSize, kernel_size, name())));
}

void Conv3DBackpropInput::set_strides(const std::vector<int64_t> &stride) {
  (void)AddAttr(kStrides, api::MakeValue(CheckAndConvertUtils::CheckPositiveVector(kStrides, stride, name())));
}

void Conv3DBackpropInput::set_dilations(const std::vector<int64_t> &dilation) {
  (void)AddAttr(kDilation, api::MakeValue(CheckAndConvertUtils::CheckPositiveVector(kDilation, dilation, name())));
}

void Conv3DBackpropInput::set_pad_mode(const PadMode &pad_mode) {
  std::vector<int64_t> pad = get_pad();
  if (pad_mode == PAD) {
    for (auto item : pad) {
      CheckAndConvertUtils::Check(kPadItem, item, kGreaterEqual, 0, name());
    }
  } else {
    CheckAndConvertUtils::Check(kPad, pad, kEqual, {0, 0, 0, 0, 0, 0}, name());
  }
  int64_t swi = pad_mode;
  (void)AddAttr(kPadMode, api::MakeValue(swi));
}

void Conv3DBackpropInput::set_pad(const std::vector<int64_t> &pad_list) {
  const int64_t pad_size = 6;
  (void)CheckAndConvertUtils::CheckInteger("pad_size", SizeToLong(pad_list.size()), kEqual, pad_size, name());
  (void)AddAttr("pad_list", api::MakeValue(CheckAndConvertUtils::CheckPositiveVector("pad_list", pad_list, name())));
}

void Conv3DBackpropInput::set_mode(int64_t mode) {
  (void)AddAttr(kMode, api::MakeValue(CheckAndConvertUtils::CheckInteger(kMode, mode, kEqual, 1, name())));
}

void Conv3DBackpropInput::set_out_channel(int64_t out_channel) {
  (void)AddAttr(kOutChannel,
                api::MakeValue(CheckAndConvertUtils::CheckInteger(kOutChannel, out_channel, kGreaterThan, 0, name())));
}

void Conv3DBackpropInput::set_group(int64_t group) {
  (void)AddAttr(kGroup, api::MakeValue(CheckAndConvertUtils::CheckInteger(kGroup, group, kGreaterThan, 0, name())));
}

void Conv3DBackpropInput::set_format(const Format &format) {
  int64_t f = format;
  (void)AddAttr(kFormat, api::MakeValue(f));
}
// get value
std::vector<int64_t> Conv3DBackpropInput::get_kernel_size() const {
  auto value_ptr = GetAttr(kKernelSize);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> Conv3DBackpropInput::get_strides() const {
  auto value_ptr = GetAttr(kStrides);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> Conv3DBackpropInput::get_dilations() const {
  auto value_ptr = GetAttr("dilations");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::string Conv3DBackpropInput::get_pad_mode() const {
  auto value_ptr = GetAttr(kPadMode);
  return GetValue<std::string>(value_ptr);
}

std::vector<int64_t> Conv3DBackpropInput::get_pad() const {
  auto value_ptr = GetAttr("pad_list");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

int64_t Conv3DBackpropInput::get_mode() const {
  auto value_ptr = GetAttr(kMode);
  return GetValue<int64_t>(value_ptr);
}

int64_t Conv3DBackpropInput::get_out_channel() const {
  auto value_ptr = GetAttr(kOutChannel);
  return GetValue<int64_t>(value_ptr);
}

int64_t Conv3DBackpropInput::get_group() const {
  auto value_ptr = GetAttr(kGroup);
  return GetValue<int64_t>(value_ptr);
}

std::string Conv3DBackpropInput::get_format() const {
  auto value_ptr = GetAttr(kFormat);
  return GetValue<std::string>(value_ptr);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Conv3DBackpropInput, prim::kPrimConv3DBackpropInput, Conv3DBackpropInputInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
