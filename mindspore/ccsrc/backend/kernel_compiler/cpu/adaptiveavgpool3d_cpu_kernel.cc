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

#include "backend/kernel_compiler/cpu/adaptiveavgpool3d_cpu_kernel.h"
#include <cmath>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t k5D = 5;
constexpr size_t k4D = 4;
constexpr size_t kOutputSizeD = 1;
constexpr size_t kOutputSizeLen3 = 3;
constexpr size_t kOutputSizeLen1 = 1;
constexpr size_t kInputsNum = 2;
constexpr size_t kOutputsNum = 1;
constexpr size_t kIdx1st = 0;
constexpr size_t kIdx2nd = 1;
constexpr size_t kIdx3rd = 2;
constexpr size_t kIdxR1st = -1;
constexpr size_t kIdxR2nd = -2;
constexpr size_t kIdxR3rd = -3;
constexpr size_t kIdxR4th = -4;
}  // namespace

template <typename SCALAR_T>
struct AdaptiveCalcArgs {
  SCALAR_T *input_data = nullptr;
  SCALAR_T *output_data = nullptr;
  int64_t size_d = 0;
  int64_t in_size_t = 0;
  int64_t in_size_h = 0;
  int64_t in_size_w = 0;
  int64_t out_size_t = 0;
  int64_t out_size_h = 0;
  int64_t out_size_w = 0;
  int64_t in_stride_d = 0;
  int64_t in_stride_t = 0;
  int64_t in_stride_h = 0;
  int64_t in_stride_w = 0;
};

inline int64_t StartIndex(int64_t offset, int64_t out_size, int64_t in_size) {
  if (out_size == 0) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d out_size can't be 0";
  }
  return static_cast<int64_t>(std::floor(static_cast<float>(offset * in_size) / out_size));
}

inline int64_t EndIndex(int64_t offset, int64_t out_size, int64_t in_size) {
  if (out_size == 0) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d out_size can't be 0";
  }
  return static_cast<int64_t>(std::ceil(static_cast<float>((offset + 1) * in_size) / out_size));
}

template <typename DATA_T>
void AdaptiveAvgPool3dCPUKernel<DATA_T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != kInputsNum) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but AdaptiveAvgPool3d needs 2 input.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kOutputsNum) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but AdaptiveAvgPool3d needs 1 output.";
  }
  input_dim_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  output_size_dims = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
}

template <typename SCALAR_T>
bool AdaptiveAvgPool3dOutFrame(AdaptiveCalcArgs<SCALAR_T> args, int64_t num) {
  auto shard_frame = [&](int64_t start, int64_t end) {
    MS_EXCEPTION_IF_NULL(args.input_data);
    MS_EXCEPTION_IF_NULL(args.output_data);
    for (auto d = start; d < end; d++) {
      /* loop over output */
      for (int64_t out_t = 0; out_t < args.out_size_t; out_t++) {
        int in_start_t = StartIndex(out_t, args.out_size_t, args.in_size_t);
        int in_end_t = EndIndex(out_t, args.out_size_t, args.in_size_t);
        int span_t = in_end_t - in_start_t;
        for (int64_t out_h = 0; out_h < args.out_size_h; out_h++) {
          int in_start_h = StartIndex(out_h, args.out_size_h, args.in_size_h);
          int in_end_h = EndIndex(out_h, args.out_size_h, args.in_size_h);
          int span_h = in_end_h - in_start_h;
          for (int64_t out_w = 0; out_w < args.out_size_w; out_w++) {
            int in_start_w = StartIndex(out_w, args.out_size_w, args.in_size_w);
            int in_end_w = EndIndex(out_w, args.out_size_w, args.in_size_w);
            int span_w = in_end_w - in_start_w;
            // local pointers
            SCALAR_T *in_point = args.input_data + d * args.in_stride_d + in_start_t * args.in_stride_t +
                                 in_start_h * args.in_stride_h + in_start_w * args.in_stride_w;
            SCALAR_T *out_point = args.output_data + d * args.out_size_t * args.out_size_h * args.out_size_w +
                                  out_t * args.out_size_h * args.out_size_w + out_h * args.out_size_w + out_w;

            /* compute local average */
            double sum = 0;
            for (int in_t = 0; in_t < span_t; in_t++) {
              for (int in_h = 0; in_h < span_h; in_h++) {
                for (int in_w = 0; in_w < span_w; in_w++) {
                  SCALAR_T val =
                    *(in_point + in_t * args.in_stride_t + in_h * args.in_stride_h + in_w * args.in_stride_w);
                  sum += static_cast<double>(val);
                }
              }
            }
            /* set output to local average */
            *out_point = SCALAR_T(sum / span_t / span_h / span_w);
          }
        }
      }
    }
  };
  shard_frame(0, args.size_d);
  return true;
}

void check_input_output(size_t input_dims, size_t input_size, size_t output_size) {
  if (input_size != kInputsNum || output_size != kOutputsNum) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d requires 2 input and 1 output, but got " << input_size << " input and "
                      << output_size << " output.";
  }
  if (input_dims != k5D && input_dims != k4D) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d Non-empty [4D] or [5D] tensor expected for input x, but got " << input_dims;
  }
}

template <typename SCALAR_T>
bool AdaptiveAvgPool3dCPUKernel<SCALAR_T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                  const std::vector<kernel::AddressPtr> &,
                                                  const std::vector<kernel::AddressPtr> &outputs) {
  size_t input_dims = input_dim_sizes.size();
  check_input_output(input_dims, inputs.size(), outputs.size());
  if (outputs[0]->size <= 0) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d output size should be greater than 0, but got " << outputs[0];
  }
  auto input_x = reinterpret_cast<SCALAR_T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_x);
  auto output_size_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(output_size_data);

  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  auto output_dtype = AnfAlgo::GetOutputDeviceDataType(node_, 0);

  auto output_y = reinterpret_cast<SCALAR_T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_y);
  for (size_t i = 0; i < input_dims; i++) {
    if (input_dim_sizes[i] <= 0) {
      MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d: expected input x "
                           "to have non-empty spatial dimensions, but got "
                        << input_dim_sizes[i];
    }
  }
  AdaptiveCalcArgs<SCALAR_T> args;
  std::vector<size_t> output_shape(input_dim_sizes);
  constexpr int64_t kIdxSizeD = -4;
  constexpr int64_t kIdxInSizeT = -3;
  constexpr int64_t kIdxInSizeH = -2;
  constexpr int64_t kIdxInSizeW = -1;
  args.size_d = input_dim_sizes.end()[kIdxSizeD];
  args.in_size_t = input_dim_sizes.end()[kIdxInSizeT];
  args.in_size_h = input_dim_sizes.end()[kIdxInSizeH];
  args.in_size_w = input_dim_sizes.end()[kIdxInSizeW];
  // strides
  args.in_stride_w = 1;
  args.in_stride_h = args.in_size_w;
  args.in_stride_t = args.in_stride_h * args.in_size_h;
  args.in_stride_d = args.in_stride_t * args.in_size_t;
  auto output_size_dim_num = output_size_dims.size();
  if (output_size_dim_num == kOutputSizeD) {
    int32_t output_size_shape_dims = output_size_dims[0];
    if (output_size_shape_dims == kOutputSizeLen3) {
      args.out_size_t = output_size_data[kIdx1st] == -1 ? input_dim_sizes.end()[kIdxR3rd] : output_size_data[kIdx1st];
      args.out_size_h = output_size_data[kIdx2nd] == -1 ? input_dim_sizes.end()[kIdxR2nd] : output_size_data[kIdx2nd];
      args.out_size_w = output_size_data[kIdx3rd] == -1 ? input_dim_sizes.end()[kIdxR1st] : output_size_data[kIdx3rd];
      // set output shape
      for (size_t i = 0; i < kOutputSizeLen3; i++) {
        output_shape.end()[i - kOutputSizeLen3] = output_size_data[i];
      }
    } else if (output_size_shape_dims == kOutputSizeLen1) {
      args.out_size_t = output_size_data[kIdx1st];
      args.out_size_h = output_size_data[kIdx1st];
      args.out_size_w = output_size_data[kIdx1st];
      // set output shape
      for (size_t i = 0; i < kOutputSizeLen3; i++) {
        output_shape.end()[-i] = output_size_data[kIdx1st];
      }
    } else {
      MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d output_size must of shape [3], but got " << output_size_shape_dims;
    }
  } else {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3d dimension of output_size must be 1, but got " << output_size_dim_num;
  }
  // refresh output shape
  AnfAlgo::SetOutputInferTypeAndShape({output_dtype}, {output_shape}, node_.get());
  // indices will contain i,j locations for each output point
  args.input_data = input_x;
  args.output_data = output_y;
  int64_t num = std::accumulate(input_dim_sizes.cbegin(), input_dim_sizes.cend(), 1, std::multiplies<int64_t>{});
  // resize output
  if (input_dims == k4D) {
    AdaptiveAvgPool3dOutFrame<SCALAR_T>(args, num);
  } else {
    auto shard_template = [&](int64_t start, int64_t end) {
      for (auto b = start; b < end; b++) {
        AdaptiveCalcArgs<SCALAR_T> sub_args = args;
        sub_args.input_data = args.input_data + b * args.in_stride_d * args.size_d;
        sub_args.output_data = args.output_data + b * args.size_d * args.out_size_t * args.out_size_h * args.out_size_w;
        AdaptiveAvgPool3dOutFrame<SCALAR_T>(sub_args, num);
      }
    };
    shard_template(0, input_dim_sizes[0]);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
