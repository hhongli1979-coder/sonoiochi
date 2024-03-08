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

#include <vector>
#include "backend/common/expander/fallback/fallback_irbuilder.h"
#include "include/common/utils/utils.h"
#include "ops/op_utils.h"
#include "ops/ops_func_impl/conv_2d.h"
#include "ops/conv_pool_op_name.h"
#include "ops/nn_op_name.h"
#include "include/api/format.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace expander {
namespace {
ShapeVector ConvToNHWC(const ShapeVector &v) {
  const auto kVecSize = 4;
  if (v.size() != kVecSize) {
    MS_LOG(EXCEPTION) << "v size is invalid, v size:" << v.size();
  }

  ShapeVector new_v(v);
  new_v[kIndex0] = v[kIndex1];
  new_v[kIndex1] = v[kIndex2];
  new_v[kIndex2] = v[kIndex3];
  new_v[kIndex3] = 1;
  return new_v;
}
}  // namespace

REG_FALLBACK_BUILDER("VmapStackAssign").SetBody(BODYFUNC(ib) {
  constexpr const size_t kInputLowerLimit = 4;
  auto &inputs = ib->GetInputs();
  if (inputs.size() < kInputLowerLimit) {
    MS_LOG(INFO) << "In VmapStackAssign, inputs size must be greater than 3, but got " << inputs.size() << ".";
    return {};
  }
  // The input format is: [stacked_parameter, param1, param2, ...(a batch of parameters), UMonad].
  auto params_size = inputs.size() - kIndex2;
  NodePtrList params_to_stack;
  params_to_stack.reserve(params_size);
  (void)params_to_stack.emplace_back(ib->Depend(inputs[kIndex1], inputs.back()));
  (void)params_to_stack.insert(params_to_stack.end(), inputs.begin() + kIndex2, inputs.end() - kIndex1);
  std::vector<int64_t> dyn_input_sizes = {SizeToLong(params_size)};
  auto stacked_para = ib->Emit("Stack", params_to_stack,
                               {{"axis", MakeValue<int64_t>(0LL)},
                                {"N", MakeValue<int64_t>(SizeToLong(params_size))},
                                {kAttrDynInputSizes, MakeValue(dyn_input_sizes)}});
  auto assigned_param = ib->Emit("Assign", {inputs[0], stacked_para});
  // the VmapStackAssign's output shape is always [1], and dtype is kInt32.
  auto result = ib->Depend(ib->Tensor(std::vector<int>{0}, kInt32), assigned_param);
  return {result};
});

REG_FALLBACK_BUILDER("Conv2DGrad").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex1);
  auto w = ib->GetInput(kIndex2);
  auto dout = ib->GetInput(kIndex0);
  auto x_shape = ib->Shape(x);
  auto w_shape = ib->Shape(w);
  auto bias_value = ib->GetInput(kIndex3);

  auto out_channel_value = ib->GetInput(kIndex4);
  auto kernel_size_value = ib->GetInput(kIndex5);
  auto mode_value = ib->GetInput(kIndex6);
  auto pad_mode_value = ib->GetInput(kIndex7);
  auto pad_value = ib->GetInput(kIndex8);
  auto stride_value = ib->GetInput(kIndex9);
  auto dilation_value = ib->GetInput(kIndex10);
  auto group_value = ib->GetInput(kIndex11);
  auto data_format_value = ib->GetInput(kIndex12);
  auto output_mask_value = ib->GetInput(kIndex13);

  auto out_channel_opt = ops::GetScalarValue<int64_t>(out_channel_value->BuildValue());
  auto kernel_size_opt = ops::GetArrayValue<int64_t>(kernel_size_value->BuildValue());
  auto mode_opt = ops::GetScalarValue<int64_t>(mode_value->BuildValue());
  auto pad_mode_opt = ops::GetScalarValue<int64_t>(pad_mode_value->BuildValue());
  auto pad_opt = ops::GetArrayValue<int64_t>(pad_value->BuildValue());
  auto stride_opt = ops::GetArrayValue<int64_t>(stride_value->BuildValue());
  auto dilation_opt = ops::GetArrayValue<int64_t>(dilation_value->BuildValue());
  auto group_opt = ops::GetScalarValue<int64_t>(group_value->BuildValue());
  auto data_format_opt = ops::GetScalarValue<int64_t>(data_format_value->BuildValue());
  auto output_mask_opt = ops::GetArrayValue<int64_t>(output_mask_value->BuildValue());
  if (!mode_opt.has_value() || !pad_mode_opt.has_value() || !pad_opt.has_value() || !stride_opt.has_value() ||
      !dilation_opt.has_value() || !group_opt.has_value() || !data_format_opt.has_value() ||
      !output_mask_opt.has_value()) {
    MS_LOG(EXCEPTION) << "For Conv2D bprop,get input data failed.";
  }

  const auto &output_mask = output_mask_opt.value();
  const auto kOutputMaskNum = 3;
  (void)CheckAndConvertUtils::CheckInteger("output_mask size", SizeToLong(output_mask.size()), kEqual, kOutputMaskNum,
                                           "Conv2DGrad");

  NodePtr dbias = nullptr;
  auto bias_type = bias_value->abstract()->BuildType();
  if (bias_type->isa<TypeNone>()) {
    dbias = ib->Tensor(0, x->dtype());
  } else if (!output_mask[kIndex2]) {
    dbias = ib->ZerosLike(bias_value);
  } else {
    dbias = ib->Emit(kBiasAddGradOpName, {dout, data_format_value});
  }

  auto to_pad_shape_vector_func = [](ops::ArrayValue<int64_t> in) {
    ShapeVector o = {1, 1};
    for (size_t i = 0; i < in.size(); i++) {
      o.push_back(in[i]);
    }
    return o;
  };

  int64_t out_channel{abstract::Shape::kShapeDimAny};
  if (out_channel_opt.has_value()) {
    out_channel = out_channel_opt.value();
  }

  std::vector<int64_t> kernel_size;
  if (kernel_size_opt.has_value()) {
    kernel_size = kernel_size_opt.value().ToVector();
  } else {
    kernel_size = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
  }

  auto mode = mode_opt.value();
  auto pad_mode = pad_mode_opt.value();
  auto pad = pad_opt.value().ToVector();
  auto stride = to_pad_shape_vector_func(stride_opt.value());
  auto dilation = to_pad_shape_vector_func(dilation_opt.value());
  auto group = group_opt.value();
  auto data_format = data_format_opt.value();

  auto x_shape_vec = x->shape();
  auto get_2d_vec = [](const std::vector<int64_t> &ori_vec) -> std::vector<int64_t> {
    if (ori_vec.size() == 2) {
      return ori_vec;
    } else if (ori_vec.size() == 4) {
      return {ori_vec[kIndex2], ori_vec[kIndex3]};
    } else {
      MS_LOG(EXCEPTION) << "ori_vec size is invalid, ori_vec size:" << ori_vec.size();
    }
  };
  const auto &stride_fix = get_2d_vec(stride);
  const auto &dilation_fix = get_2d_vec(dilation);
  const auto &pad_list_vec = ops::GetConv2DPadList(x_shape_vec, kernel_size, stride_fix, dilation_fix, pad, pad_mode,
                                                   static_cast<Format>(data_format));
  auto pad_list = MakeValue(pad_list_vec);

  static const std::vector<std::string> pad_mods = {"PAD", "SAME", "VALID"};
  auto dx = output_mask[kIndex0]
              ? ib->Emit(kConv2DBackpropInputOpName, {dout, w, x_shape},
                         {{"mode", MakeValue(mode)},
                          {"dilation", MakeValue(data_format == Format::NHWC ? ConvToNHWC(dilation) : dilation)},
                          {"stride", MakeValue(data_format == Format::NHWC ? ConvToNHWC(stride) : stride)},
                          {"group", MakeValue(group)},
                          {"groups", MakeValue(group)},
                          {"format", MakeValue(FormatEnumToString(static_cast<Format>(data_format)))},
                          {"data_format", MakeValue(FormatEnumToString(static_cast<Format>(data_format)))},
                          {"out_channel", MakeValue(out_channel)},
                          {"kernel_size", MakeValue(kernel_size)},
                          {"pad_mode", MakeValue(pad_mods[pad_mode])},
                          {"pad", MakeValue(pad)},
                          {"pad_list", pad_list}})
              : ib->ZerosLike(x);
  auto dw = output_mask[kIndex1]
              ? ib->Emit("Conv2DBackpropFilter", {dout, x, w_shape},
                         {{"mode", MakeValue(mode)},
                          {"dilation", MakeValue(dilation)},
                          {"stride", MakeValue(stride)},
                          {"group", MakeValue(group)},
                          {"groups", MakeValue(group)},
                          {"format", MakeValue(FormatEnumToString(static_cast<Format>(data_format)))},
                          {"data_format", MakeValue(FormatEnumToString(static_cast<Format>(data_format)))},
                          {"out_channel", MakeValue(out_channel)},
                          {"kernel_size", MakeValue(kernel_size)},
                          {"pad_mode", MakeValue(pad_mods[pad_mode])},
                          {"pad", MakeValue(pad)},
                          {"pad_list", pad_list}})
              : ib->ZerosLike(w);
  return {dx, dw, dbias};
});

REG_FALLBACK_BUILDER("VmapUnstackAssign").SetBody(BODYFUNC(ib) {
  constexpr const size_t kInputLowerLimit = 4;
  auto &inputs = ib->GetInputs();
  if (inputs.size() < kInputLowerLimit) {
    MS_LOG(INFO) << "In VmapUnstackAssign, inputs size must be greater than 3, but got " << inputs.size() << ".";
    return {};
  }
  // The input format is: [stacked_parameter, param1, param2, ...(a batch of parameters), UMonad].
  auto params_size = inputs.size() - kIndex2;
  auto input_param = ib->Emit("Load", {inputs[kIndex0], inputs.back()});
  auto unstacked_para = ib->Emit("Unstack", {input_param}, {{"axis", MakeValue<int64_t>(0LL)}});

  NodePtrList res;
  res.reserve(params_size);
  for (size_t i = 0; i < params_size; i++) {
    auto getitem = ib->TupleGetItem(unstacked_para, i);
    auto result = ib->Emit("Assign", {inputs[i + kIndex1], getitem});
    (void)res.emplace_back(std::move(result));
  }
  auto res_tuple = ib->MakeTuple(res);
  // the VmapStackAssign's output shape is always [1], and dtype is kInt32.
  auto result = ib->Depend(ib->Tensor(std::vector<int>{0}, kInt32), res_tuple);
  return {result};
});

REG_FALLBACK_BUILDER("Contiguous").SetBody(BODYFUNC(ib) { return {ib->GetInput(kIndex0)}; });
}  // namespace expander
}  // namespace mindspore
