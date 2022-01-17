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

#include "backend/kernel_compiler/cpu/adaptiveavgpool3dgrad_cpu_kernel.h"
#include <cmath>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t k5D = 5;
constexpr size_t k4D = 4;
constexpr size_t kInputsNum = 2;
constexpr size_t kOutputsNum = 1;
constexpr int64_t kIdxR4th = -4;
constexpr int64_t kIdxR3rd = -3;
constexpr int64_t kIdxR2nd = -2;
constexpr int64_t kIdxR1st = -1;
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
};

inline int64_t StartIndex(int64_t offset, int64_t out_size, int64_t in_size) {
  if (out_size == 0) {
    MS_LOG(EXCEPTION) << "ValueError: AdaptiveAvgPool3dGrad out_size can't be 0";
  }
  return static_cast<int64_t>(std::floor(static_cast<float>(offset * in_size) / out_size));
}

inline int64_t EndIndex(int64_t offset, int64_t out_size, int64_t in_size) {
  if (out_size == 0) {
    MS_LOG(EXCEPTION) << "ValueError: AdaptiveAvgPool3dGrad out_size can't be 0";
  }
  return static_cast<int64_t>(std::ceil(static_cast<float>((offset + 1) * in_size) / out_size));
}

template <typename DATA_T>
void AdaptiveAvgPool3dGradCPUKernel<DATA_T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != kInputsNum) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but AdaptiveAvgPool3dGrad needs 2 input.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kOutputsNum) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but AdaptiveAvgPool3dGrad needs 1 output.";
  }
  grad_output_dim_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  orig_input_shape_dim_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  grad_input_dim_sizes = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
}

template <typename SCALAR_T>
bool AdaptiveAvgPool3dGradOutFrame(AdaptiveCalcArgs<SCALAR_T> args) {
  auto shard_frame = [&](int64_t start, int64_t end) {
    for (auto d = start; d < end; d++) {
      SCALAR_T *grad_input_p_d = args.input_data + d * args.in_size_t * args.in_size_w * args.in_size_h;
      SCALAR_T *grad_output_p_d = args.output_data + d * args.out_size_t * args.out_size_w * args.out_size_h;
      /* calculate average */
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
            SCALAR_T grad_delta =
              grad_output_p_d[out_t * args.out_size_h * args.out_size_w + out_h * args.out_size_w + out_w] / span_t /
              span_h / span_w;
            for (int in_t = in_start_t; in_t < in_end_t; in_t++) {
              for (int in_h = in_start_h; in_h < in_end_h; in_h++) {
                for (int in_w = in_start_w; in_w < in_end_w; in_w++) {
                  grad_input_p_d[in_t * args.in_size_h * args.in_size_w + in_h * args.in_size_w + in_w] += grad_delta;
                }
              }
            }
          }
        }
      }
    }
  };
  shard_frame(0, args.size_d);
  return true;
}

template <typename SCALAR_T>
bool AdaptiveAvgPool3dGradCPUKernel<SCALAR_T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                      const std::vector<kernel::AddressPtr> &,
                                                      const std::vector<kernel::AddressPtr> &outputs) {
  if (orig_input_shape_dim_sizes.size() != 1) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3dGrad: Non-empty [1D] tensor expected for orig_input_shape, "
                         "but got dimension size "
                      << orig_input_shape_dim_sizes.size();
  }
  int32_t orig_input_shape_dims = orig_input_shape_dim_sizes[0];

  if (orig_input_shape_dims != k4D && orig_input_shape_dims != k5D) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3dGrad: Non-empty [4D] or [5D] tensor expected for orig_input, "
                         "but got dimension size "
                      << orig_input_shape_dims;
  }
  auto orig_input_shape_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(orig_input_shape_data);
  for (int32_t i = 0; i < orig_input_shape_dims; i++) {
    if (orig_input_shape_data[i] <= 0) {
      MS_LOG(EXCEPTION) << "AdaptiveAvgPool3dGrad: expected orig_input to have "
                           "non-empty spatial dimensions, but got "
                        << orig_input_shape_data[i];
    }
  }
  size_t grad_output_dims = grad_output_dim_sizes.size();
  if (grad_output_dims != k4D && grad_output_dims != k5D) {
    MS_LOG(EXCEPTION) << "AdaptiveAvgPool3dGrad: Non-empty [4D] or [5D] tensor expected for input_grad, "
                         "but got dimension size"
                      << grad_output_dims;
  }
  AdaptiveCalcArgs<SCALAR_T> args;
  args.size_d = orig_input_shape_data[orig_input_shape_dims + kIdxR4th];
  args.in_size_t = orig_input_shape_data[orig_input_shape_dims + kIdxR3rd];
  args.in_size_h = orig_input_shape_data[orig_input_shape_dims + kIdxR2nd];
  args.in_size_w = orig_input_shape_data[orig_input_shape_dims + kIdxR1st];
  args.out_size_t = grad_output_dim_sizes.end()[kIdxR3rd];
  args.out_size_h = grad_output_dim_sizes.end()[kIdxR2nd];
  args.out_size_w = grad_output_dim_sizes.end()[kIdxR1st];
  auto input_data_ptr = reinterpret_cast<SCALAR_T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_data_ptr);
  int64_t output_num =
    std::accumulate(grad_input_dim_sizes.cbegin(), grad_input_dim_sizes.cend(), 1, std::multiplies<int64_t>{});
  std::fill_n(input_data_ptr, output_num, SCALAR_T(0));
  auto output_data_ptr = reinterpret_cast<SCALAR_T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_data_ptr);
  // resize output
  if (orig_input_shape_dims == k4D) {
    args.input_data = input_data_ptr;
    args.output_data = output_data_ptr;
    AdaptiveAvgPool3dGradOutFrame<SCALAR_T>(args);
  } else {
    auto shard_template = [&](int64_t start, int64_t end) {
      for (auto b = start; b < end; b++) {
        AdaptiveCalcArgs<SCALAR_T> sub_args = args;
        sub_args.input_data = input_data_ptr + b * args.size_d * args.in_size_t * args.in_size_h * args.in_size_w;
        sub_args.output_data = output_data_ptr + b * args.size_d * args.out_size_t * args.out_size_h * args.out_size_w;
        AdaptiveAvgPool3dGradOutFrame<SCALAR_T>(sub_args);
      }
    };
    shard_template(0, orig_input_shape_data[0]);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
