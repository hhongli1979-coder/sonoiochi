/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_CONV3D_BACKPROP_FILTER_H_
#define MINDSPORE_CORE_OPS_CONV3D_BACKPROP_FILTER_H_
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "mindapi/base/format.h"

namespace mindspore {
namespace ops {
constexpr auto kNameConv3DBackpropFilter = "Conv3DBackpropFilter";
class MIND_API Conv3DBackpropFilter : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Conv3DBackpropFilter);
  Conv3DBackpropFilter() : BaseOperator(kNameConv3DBackpropFilter) {
    InitIOName({"input", "out_backprop", "filter_sizes"}, {"output"});
  }
  void Init(int64_t out_channel, const std::vector<int64_t> &kernel_size, int64_t mode = 1,
            const PadMode &pad_mode = VALID, const std::vector<int64_t> &pad = {0, 0, 0, 0, 0, 0},
            const std::vector<int64_t> &stride = {1, 1, 1, 1, 1},
            const std::vector<int64_t> &dilation = {1, 1, 1, 1, 1}, int64_t group = 1, const Format &format = NCDHW);
  void set_out_channel(const int64_t out_channel);
  void set_kernel_size(const std::vector<int64_t> &kernel_size);
  void set_mode(const int64_t mode);
  void set_pad_mode(const PadMode &pad_mode);
  void set_pad(const std::vector<int64_t> &pad);
  void set_stride(const std::vector<int64_t> &stride);
  void set_dilation(const std::vector<int64_t> &dilation);
  void set_group(const int64_t group);
  void set_format(const Format &format);
  void set_pad_list(const std::vector<int64_t> &pad_list);

  int64_t get_out_channel() const;
  std::vector<int64_t> get_kernel_size() const;
  int64_t get_mode() const;
  PadMode get_pad_mode() const;
  std::vector<int64_t> get_pad() const;
  std::vector<int64_t> get_stride() const;
  std::vector<int64_t> get_dilation() const;
  int64_t get_group() const;
  Format get_format() const;
  std::vector<int64_t> get_pad_list() const;
};
namespace {
constexpr size_t kConv3DBackpropFilterInputIndex = 0;
constexpr size_t kConv3DBackpropFilterDoutIndex = 1;
constexpr size_t kConv3DBackpropFilterFilterSizeIndex = 2;
constexpr size_t kConv3DBackpropFilterStrideDIndex = 2;
constexpr size_t kConv3DBackpropFilterStrideHIndex = 3;
constexpr size_t kConv3DBackpropFilterStrideWIndex = 4;
constexpr size_t kConv3DBackpropFilterKernelDIndex = 0;
constexpr size_t kConv3DBackpropFilterKernelHIndex = 1;
constexpr size_t kConv3DBackpropFilterKernelWIndex = 2;
constexpr size_t kConv3DBackpropFilterDilationDIndex = 2;
constexpr size_t kConv3DBackpropFilterDilationHIndex = 3;
constexpr size_t kConv3DBackpropFilterDilationWIndex = 4;
constexpr int kConv3DBackpropFilterPadHalf = 2;
constexpr int64_t kConv3DBackpropFilterPadSize = 6;
constexpr int64_t kConv3DBackpropFilterStrideSize = 5;
constexpr int64_t kConv3DBackpropFilterDilationSize = 5;

void SetConv3DBackpropPadList(const PrimitivePtr &primitive, const std::vector<int64_t> &dout_shape_norm,
                              const std::vector<int64_t> &x_size_v) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  // check
  auto kernel_size =
    CheckAndConvertUtils::CheckIntOrTupleInt("attribute[kernel_size]", primitive->GetAttr(kKernelSize), prim_name);
  auto stride = CheckAndConvertUtils::CheckIntOrTupleInt("attribute[stride]", primitive->GetAttr(kStride), prim_name);
  auto dilation =
    CheckAndConvertUtils::CheckIntOrTupleInt("attribute[dilation]", primitive->GetAttr(kDilation), prim_name);
  // The pad_mode is valid by default. If pad_mode is not valid or same, then pad.
  int64_t pad_mode;
  CheckAndConvertUtils::GetPadModEnumValue(primitive->GetAttr(kPadMode), &pad_mode, False);
  ShapeVector pad_list;
  if (pad_mode == PadMode::VALID) {
    pad_list = {0, 0, 0, 0, 0, 0};
  } else if (pad_mode == PadMode::SAME) {
    auto kernel_d = kernel_size[kConv3DBackpropFilterKernelDIndex];
    auto kernel_h = kernel_size[kConv3DBackpropFilterKernelHIndex];
    auto kernel_w = kernel_size[kConv3DBackpropFilterKernelWIndex];
    auto stride_d = stride[kConv3DBackpropFilterStrideDIndex];
    auto stride_h = stride[kConv3DBackpropFilterStrideHIndex];
    auto stride_w = stride[kConv3DBackpropFilterStrideWIndex];
    auto dilation_d = dilation[kConv3DBackpropFilterDilationDIndex];
    auto dilation_h = dilation[kConv3DBackpropFilterDilationHIndex];
    auto dilation_w = dilation[kConv3DBackpropFilterDilationWIndex];
    int64_t pad_head = abstract::Shape::SHP_ANY;
    int64_t pad_tail = abstract::Shape::SHP_ANY;
    int64_t pad_top = abstract::Shape::SHP_ANY;
    int64_t pad_bottom = abstract::Shape::SHP_ANY;
    int64_t pad_left = abstract::Shape::SHP_ANY;
    int64_t pad_right = abstract::Shape::SHP_ANY;
    if (dout_shape_norm[kInputIndex2] != abstract::Shape::SHP_ANY &&
        x_size_v[kInputIndex2] != abstract::Shape::SHP_ANY) {
      auto pad_needed_d =
        (dout_shape_norm[kInputIndex2] - 1) * stride_d + dilation_d * (kernel_d - 1) + 1 - x_size_v[kInputIndex2];
      pad_needed_d = 0 > pad_needed_d ? 0 : pad_needed_d;
      pad_head = pad_needed_d / kConv3DBackpropFilterPadHalf;
      pad_tail = pad_needed_d - pad_head;
    }
    if (dout_shape_norm[kInputIndex3] != abstract::Shape::SHP_ANY &&
        x_size_v[kInputIndex3] != abstract::Shape::SHP_ANY) {
      auto pad_needed_h =
        (dout_shape_norm[kInputIndex3] - 1) * stride_h + dilation_h * (kernel_h - 1) + 1 - x_size_v[kInputIndex3];
      pad_needed_h = 0 > pad_needed_h ? 0 : pad_needed_h;
      pad_top = pad_needed_h / kConv3DBackpropFilterPadHalf;
      pad_bottom = pad_needed_h - pad_top;
    }
    if (dout_shape_norm[kInputIndex4] != abstract::Shape::SHP_ANY &&
        x_size_v[kInputIndex4] != abstract::Shape::SHP_ANY) {
      auto pad_needed_w =
        (dout_shape_norm[kInputIndex4] - 1) * stride_w + dilation_w * (kernel_w - 1) + 1 - x_size_v[kInputIndex4];
      pad_needed_w = 0 > pad_needed_w ? 0 : pad_needed_w;
      pad_left = pad_needed_w / kConv3DBackpropFilterPadHalf;
      pad_right = pad_needed_w - pad_left;
    }
    pad_list = {pad_head, pad_tail, pad_top, pad_bottom, pad_left, pad_right};
  } else if (pad_mode == PadMode::PAD) {
    pad_list = CheckAndConvertUtils::CheckIntOrTupleInt("attribute[pad]", primitive->GetAttr(kPad), prim_name);
  }
  (void)primitive->AddAttr(kPadList, MakeValue(pad_list));
}
}  // namespace
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_Conv3DBackpropFilter_H_
