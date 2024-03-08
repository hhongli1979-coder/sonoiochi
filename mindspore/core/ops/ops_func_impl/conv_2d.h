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

#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_CONV_2D_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_CONV_2D_H_

#include <memory>
#include <vector>
#include <string>
#include <algorithm>
#include "ops/op_name.h"
#include "ops/ops_func_impl/op_func_impl.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
// Dynamic refactor get conv2d from resize instead of from primitive attr.
template <typename T>
std::vector<T> GetConv2DPadList(const ShapeVector &x_shape, const std::vector<int64_t> &kernel,
                                const std::vector<T> &stride, const std::vector<T> &dilation,
                                const std::vector<T> &padding, int64_t pad_mode, Format data_format) {
  if (pad_mode == PadMode::VALID) {
    return {0, 0, 0, 0};
  } else if (pad_mode == PadMode::SAME) {
    if (IsDynamicRank(x_shape)) {
      return {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
              abstract::Shape::kShapeDimAny};
    }
    const auto shape_size = 4;
    const auto shape_size_without_nc = 2;
    const std::string &prim_name = "Conv2D";
    (void)CheckAndConvertUtils::CheckInteger("x shape size", SizeToLong(x_shape.size()), kEqual, shape_size, prim_name);
    (void)CheckAndConvertUtils::CheckInteger("padding size", SizeToLong(padding.size()), kEqual, shape_size, prim_name);
    (void)CheckAndConvertUtils::CheckInteger("kernel size", SizeToLong(kernel.size()), kEqual, shape_size_without_nc,
                                             prim_name);
    (void)CheckAndConvertUtils::CheckInteger("stride size", SizeToLong(stride.size()), kEqual, shape_size_without_nc,
                                             prim_name);
    (void)CheckAndConvertUtils::CheckInteger("dilation size", SizeToLong(dilation.size()), kEqual,
                                             shape_size_without_nc, prim_name);

    uint64_t h_axis = data_format == static_cast<int64_t>(Format::NHWC) ? 1 : 2;
    uint64_t w_axis = data_format == static_cast<int64_t>(Format::NHWC) ? 2 : 3;
    std::vector<T> pad_list;
    if (x_shape[h_axis] == abstract::Shape::kShapeDimAny) {
      (void)pad_list.emplace_back(static_cast<T>(abstract::Shape::kShapeDimAny));
      (void)pad_list.emplace_back(static_cast<T>(abstract::Shape::kShapeDimAny));
    } else {
      int64_t output_hw0 = static_cast<int64_t>(std::ceil((x_shape[h_axis] * 1.0) / stride[0]));
      int64_t pad_needed_h = (output_hw0 - 1) * stride[0] + dilation[0] * (kernel[0] - 1) + 1 - x_shape[h_axis];
      pad_needed_h = std::max(int64_t(0), pad_needed_h);
      (void)pad_list.emplace_back(static_cast<T>(std::floor(pad_needed_h / 2)));
      (void)pad_list.emplace_back(static_cast<T>(pad_needed_h - pad_list.at(0)));
    }

    if (x_shape[w_axis] == abstract::Shape::kShapeDimAny) {
      (void)pad_list.emplace_back(static_cast<T>(abstract::Shape::kShapeDimAny));
      (void)pad_list.emplace_back(static_cast<T>(abstract::Shape::kShapeDimAny));
    } else {
      int64_t output_hw1 = static_cast<int64_t>(std::ceil((x_shape[w_axis] * 1.0) / stride[1]));
      int64_t pad_needed_w = (output_hw1 - 1) * stride[1] + dilation[1] * (kernel[1] - 1) + 1 - x_shape[w_axis];
      pad_needed_w = std::max(int64_t(0), pad_needed_w);
      (void)pad_list.emplace_back(static_cast<T>(std::floor(pad_needed_w / 2)));
      (void)pad_list.emplace_back(static_cast<T>(pad_needed_w - pad_list.at(kInputIndex2)));
    }
    return pad_list;
  } else if (pad_mode == PadMode::PAD) {
    return padding;
  } else {
    MS_LOG(EXCEPTION) << "pad_mode is invalid, pad_mode:" << pad_mode;
  }
}

class MIND_API Conv2DFuncImpl : public OpFuncImpl {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
};

}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_CONV_2D_H_
