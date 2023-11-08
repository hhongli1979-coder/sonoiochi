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

#include "ops/ops_func_impl/im2col.h"

#include <string>
#include <memory>
#include <vector>

#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {

constexpr size_t size_2 = 2;
constexpr size_t size_4 = 4;

void CheckVectorNoneZero(const std::string &arg_name, const ArrayValue<int64_t> &arg_array,
                         const std::string &prim_name) {
  std::ostringstream buffer;
  buffer << "For primitive[" << prim_name << "], the attribute[" << arg_name
         << "] should be a vector with all positive item. but got ";
  if (arg_array.HasUnknownValue()) {
    buffer << arg_array.ToString() << ".";
    MS_EXCEPTION(ValueError) << buffer.str();
  }
  size_t element_size = arg_array.size();
  for (size_t i = 0; i < element_size; i++) {
    if (arg_array[i] == 0) {
      buffer << arg_array.ToString() << ".";
      MS_EXCEPTION(ValueError) << buffer.str();
    }
  }
}

void InputDataCheck(const ArrayValue<int64_t> &ksizes_opt, const ArrayValue<int64_t> &strides_opt,
                    const ArrayValue<int64_t> &dilations_opt, const ArrayValue<int64_t> &pads_opt) {
  if (ksizes_opt.size() == 0 || ksizes_opt.size() > size_2) {
    MS_EXCEPTION(ValueError)
      << "For Im2Col, the element number of ksizes must be 1 or 2 when x_format only support NCHW, but get "
      << ksizes_opt.size() << " elements in ksizes.";
  }
  if (strides_opt.size() == 0 || strides_opt.size() > size_2) {
    MS_EXCEPTION(ValueError)
      << "For Im2Col, the element number of strides must be 1 or 2 when x_format only support NCHW, but get "
      << strides_opt.size() << " elements in strides.";
  }
  if (dilations_opt.size() == 0 || dilations_opt.size() > size_2) {
    MS_EXCEPTION(ValueError)
      << "For Im2Col, the element number of dilations must be 1 or 2 when x_format only support NCHW, but get "
      << dilations_opt.size() << " elements in dilations.";
  }
  if (pads_opt.size() == 0 || (pads_opt.size() > size_2 && pads_opt.size() != size_4)) {
    MS_EXCEPTION(ValueError) << "For Im2Col, the size of pads must be 1 or 2, but get " << pads_opt.size()
                             << "elements in pads.";
  }
}

std::vector<int64_t> CheckInputHasMinusTwo(const ArrayValue<int64_t> &param) {
  auto params = param.ToVector();
  auto kNumberMinus = abstract::TensorShape::kShapeRankAny;
  auto DimAny = {kNumberMinus, kNumberMinus};
  if (params.front() == kNumberMinus) {
    params = DimAny;
  }
  return params;
}

BaseShapePtr Im2ColFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  BaseShapePtr base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  auto in_shape = base_shape->GetShapeVector();
  if (IsDynamicRank(in_shape)) {
    ShapeVector dyn_shape{abstract::TensorShape::kShapeDimAny, abstract::TensorShape::kShapeDimAny,
                          abstract::TensorShape::kShapeDimAny, abstract::TensorShape::kShapeDimAny};
    in_shape = dyn_shape;
  }
  constexpr auto x_rank = 4;
  MS_CHECK_VALUE(in_shape.size() == x_rank,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("x_rank", SizeToLong(in_shape.size()), kEqual,
                                                             SizeToLong(x_rank), primitive));
  auto ksizes_value = input_args[kInputIndex1]->GetValue();
  auto ksizes_opt = GetArrayValue<int64_t>(ksizes_value);
  auto strides_value = input_args[kInputIndex2]->GetValue();
  auto strides_opt = GetArrayValue<int64_t>(strides_value);
  auto dilations_value = input_args[kInputIndex3]->GetValue();
  auto dilations_opt = GetArrayValue<int64_t>(dilations_value);
  auto pads_value = input_args[kInputIndex4]->GetValue();
  auto pads_opt = GetArrayValue<int64_t>(pads_value);

  const auto &ksizes_t = ksizes_opt.value();
  const auto &strides_t = strides_opt.value();
  const auto &dilations_t = dilations_opt.value();
  const auto &pads_t = pads_opt.value();

  InputDataCheck(ksizes_t, strides_t, dilations_t, pads_t);

  CheckVectorNoneZero("ksizes", ksizes_t, primitive->name());
  CheckVectorNoneZero("dilations", dilations_t, primitive->name());
  CheckVectorNoneZero("strides", strides_t, primitive->name());
  CheckVectorNoneZero("pads", strides_t, primitive->name());

  auto ksizes = CheckInputHasMinusTwo(ksizes_t);
  auto strides = CheckInputHasMinusTwo(strides_t);
  auto dilations = CheckInputHasMinusTwo(dilations_t);
  auto pads = CheckInputHasMinusTwo(pads_t);

  const int64_t in_n = in_shape[kInputIndex0];
  const int64_t in_c = in_shape[kInputIndex1];
  const int64_t in_h = in_shape[kInputIndex2];
  const int64_t in_w = in_shape[kInputIndex3];
  int64_t filter_h = ksizes.front();
  int64_t filter_w = ksizes.back();
  if (filter_h == abstract::TensorShape::kShapeDimAny || filter_w == abstract::TensorShape::kShapeDimAny) {
    return std::make_shared<abstract::TensorShape>(
      ShapeVector{in_n, in_c, abstract::TensorShape::kShapeDimAny, abstract::TensorShape::kShapeDimAny});
  }

  int64_t dilation_h = dilations.front();
  int64_t dilation_w = dilations.back();
  int64_t stride_h = strides.front();
  MS_EXCEPTION_IF_ZERO("stride_h", stride_h);
  int64_t stride_w = strides.back();
  MS_EXCEPTION_IF_ZERO("stride_w", stride_w);

  int64_t out_h{0}, out_w{0}, total_block{0}, kernel_product{0};
  int64_t pad_h{0}, pad_w{0};

  pad_h = pads.front();
  pad_w = pads.back();
  if (pads.size() == size_4 && (pads[kInputIndex0] != pads[kInputIndex1] || pads[kInputIndex2] != pads[kInputIndex3])) {
    MS_EXCEPTION(ValueError) << "For Im2Col, the 1st and 2nd / 3rd and 4th padding value should be same, but got "
                             << pads;
  }

  kernel_product = filter_h * filter_w;
  // when x shape last dimensions or dilations or strides or pads is dynamic, the last dimension is dynamic.
  if (in_h == abstract::TensorShape::kShapeDimAny || in_w == abstract::TensorShape::kShapeDimAny ||
      dilation_h == abstract::TensorShape::kShapeDimAny || dilation_w == abstract::TensorShape::kShapeDimAny ||
      stride_h == abstract::TensorShape::kShapeDimAny || stride_w == abstract::TensorShape::kShapeDimAny ||
      pad_h == abstract::TensorShape::kShapeDimAny || pad_w == abstract::TensorShape::kShapeDimAny) {
    return std::make_shared<abstract::TensorShape>(
      ShapeVector{in_n, in_c, kernel_product, abstract::TensorShape::kShapeDimAny});
  }

  out_h = (in_h + pad_h + pad_h - (dilation_h * (filter_h - 1) + 1)) / stride_h + 1;
  out_w = (in_w + pad_w + pad_w - (dilation_w * (filter_w - 1) + 1)) / stride_w + 1;
  total_block = out_h * out_w;
  if (out_h < 1 || out_w < 1) {
    MS_EXCEPTION(ValueError) << "For Im2Col, given input with spatial size (" << in_n << ", " << in_c << ", " << in_h
                             << ", " << in_w << "), ksizes=(" << filter_h << ", " << filter_w << "), dilation=("
                             << dilation_h << ", " << dilation_w << ", pads=(" << pads
                             << "), calculated shape of the array of sliding blocks as (" << out_h << ", " << out_w
                             << "), but its components must be at least one.";
  }

  std::vector<int64_t> out_shape = {in_n, in_c, kernel_product, total_block};
  return std::make_shared<abstract::TensorShape>(out_shape);
}

TypePtr Im2ColFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type->Clone();
}

}  // namespace ops
}  // namespace mindspore
