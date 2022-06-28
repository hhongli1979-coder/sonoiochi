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

#include <vector>
#include <map>
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_func_map.h"
#include "include/common/utils/anfalgo.h"
#include "ir/anf.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kConv2dShapeSize = 4;

void InferHWConv2D(int64_t input, int64_t kernel, int64_t pad, int64_t stride, int64_t dilation,
                   const std::vector<size_t> &out_dim_slice, std::vector<size_t> *in_dim_slice, int64_t *start_add_pad,
                   int64_t *end_add_pad) {
  if (out_dim_slice.size() >= 2) {
    // calc start: (input_start + pad) / stride = output_start
    int64_t input_start = out_dim_slice[0] * stride - pad;
    if (input_start < 0) {
      *start_add_pad = -input_start;
      input_start = 0;
    } else {
      *start_add_pad = 0;
    }
    // calc end: (input_end_start + pad) / stride = output_end
    // input_end_end = input_end_start + dilation * (kernel - 1)
    int64_t input_end = out_dim_slice[1] * stride - pad + dilation * (kernel - 1);
    if (input_end >= input) {
      *end_add_pad = input_end - input + 1;
      input_end = input - 1;
    } else {
      *end_add_pad = 0;
    }
    *in_dim_slice = std::vector<size_t>{static_cast<size_t>(input_start), static_cast<size_t>(input_end)};
  }
}

bool CheckConv2DAttrs(const std::vector<size_t> &x_shape, const std::vector<size_t> &w_shape,
                      const std::vector<int64_t> &strides, const std::vector<int64_t> &dilations,
                      const std::vector<int64_t> &pads, const std::string &format) {
  if (x_shape.size() < kConv2dShapeSize || w_shape.size() < kConv2dShapeSize || strides.size() < kConv2dShapeSize ||
      dilations.size() < kConv2dShapeSize || pads.size() < kConv2dShapeSize) {
    MS_LOG(WARNING) << "Size of input_x or input_w or stride  dilation or pad should be 4, but got input_x size: "
                    << x_shape.size() << ", input_w size: " << w_shape.size() << ", stride size: " << strides.size()
                    << ", dilation size: " << dilations.size() << ", pad size: " << pads.size();
    return false;
  }
  if (format != kOpFormat_NCHW && format != kOpFormat_NHWC) {
    MS_LOG(WARNING) << "Format should be NCHW or NHWC, but got " << format;
    return false;
  }
  return true;
}
}  // namespace

bool Conv2dInferSliceFunc(const CNodePtr &node, const SliceTensorMap &output_slices, SliceTensorMap *input_slices) {
  MS_EXCEPTION_IF_NULL(node);
  auto x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  auto w_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 1);
  auto format = common::AnfAlgo::GetNodeAttr<std::string>(node, kAttrFormat);
  auto strides = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, kAttrStride);
  auto dilations = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, kAttrDilation);
  auto pads = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, kAttrPad);
  if (!CheckConv2DAttrs(x_shape, w_shape, strides, dilations, pads, format)) {
    return false;
  }

  bool is_nchw = format == kOpFormat_NCHW;
  int64_t input_h = is_nchw ? x_shape[kDim2] : x_shape[kDim1];
  int64_t input_w = is_nchw ? x_shape[kDim3] : x_shape[kDim2];
  int64_t stride_h = is_nchw ? strides[kDim2] : strides[kDim1];
  int64_t stride_w = is_nchw ? strides[kDim3] : strides[kDim2];
  int64_t dilation_h = is_nchw ? dilations[kDim2] : dilations[kDim1];
  int64_t dilation_w = is_nchw ? dilations[kDim3] : dilations[kDim2];
  int64_t kernel_h = is_nchw ? w_shape[kDim2] : w_shape[kDim1];
  int64_t kernel_w = is_nchw ? w_shape[kDim3] : w_shape[kDim2];
  int64_t pad_top = pads[kDim0];
  int64_t pad_left = pads[kDim2];

  if (output_slices.find(0) == output_slices.end()) {
    MS_LOG(INFO) << "No output data slice, no need to infer input.";
    return false;
  }
  std::vector<std::vector<size_t>> y_data_slice = output_slices.at(0);
  std::vector<std::vector<size_t>> x_data_slice = {{}, {}, {}, {}, {}};
  std::vector<int64_t> new_pads = pads;
  bool have_slice = false;
  for (size_t i = 0; i < y_data_slice.size(); ++i) {
    if (y_data_slice[i].size() > 0) {
      have_slice = true;
      if (i == kDim2) {
        if (input_h == -1) {
          MS_LOG(INFO) << "Input_x's dim h is dynamic, do not support split.";
          return false;
        }
        std::vector<size_t> input_h_slice;
        int64_t top_add_pad = pads[kDim0];
        int64_t bom_add_pad = pads[kDim1];
        InferHWConv2D(input_h, kernel_h, pad_top, stride_h, dilation_h, y_data_slice[i], &input_h_slice, &top_add_pad,
                      &bom_add_pad);
        new_pads[kDim0] = top_add_pad;
        new_pads[kDim1] = bom_add_pad;
        x_data_slice[i] = input_h_slice;
      } else if (i == kDim3) {
        if (input_w == -1) {
          MS_LOG(INFO) << "Input_x's dim w is dynamic, do not support split.";
          return false;
        }
        std::vector<size_t> input_w_slice;
        int64_t left_add_pad = pads[kDim2];
        int64_t right_add_pad = pads[kDim3];
        InferHWConv2D(input_w, kernel_w, pad_left, stride_w, dilation_w, y_data_slice[i], &input_w_slice, &left_add_pad,
                      &right_add_pad);
        new_pads[kDim2] = left_add_pad;
        new_pads[kDim3] = right_add_pad;
        x_data_slice[i] = input_w_slice;
      } else {
        // TODO(ycj): bool is_dynamic = (i == 0) && (x_shape[0] == -1);
        // x_data_slice[i] = is_dynamic ? std::vector<int64_t>{-1, -1} : y_data_slice[i];
        x_data_slice[i] = y_data_slice[i];
      }
    }
  }

  if (!have_slice) {
    return false;
  }
  (*input_slices)[0] = x_data_slice;
  return true;
}
}  // namespace opt
}  // namespace mindspore
