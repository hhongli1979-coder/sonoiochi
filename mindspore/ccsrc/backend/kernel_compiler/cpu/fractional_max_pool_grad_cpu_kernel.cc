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

#include "backend/kernel_compiler/cpu/fractional_max_pool_grad_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "Eigen/Dense"
#include <iostream>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputsNum = 5;
constexpr size_t kOutputsNum = 1;
static const int kInvalidMaxPoolingIndex = -1;
const int64_t kParallelDataNum = 32 * 1024;
}  // namespace

void FractionalMaxPoolGradCPUKernel::InitKernel(const CNodePtr &kernel_node){
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  overlapping_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "overlapping");
}

bool FractionalMaxPoolGradCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> & ,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.size() != kInputsNum || outputs.size() != kOutputsNum) {
    MS_LOG(EXCEPTION) << "FractionalMaxPoolGrad check input and output number failed.";
  }
  if (dtype_ == kNumberTypeInt32) {
    FractionalMaxPoolGradLaunch<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    FractionalMaxPoolGradLaunch<int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    FractionalMaxPoolGradLaunch<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    FractionalMaxPoolGradLaunch<double>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "FractionalMaxPoolGrad kernel data type " << TypeIdLabel(dtype_) << " not support.";
    return false;
  }
  return true;
}

template <typename T>
void FractionalMaxPoolGradCPUKernel::FractionalMaxPoolGradLaunch(const std::vector<AddressPtr> &inputs,
                                                         const std::vector<AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  typedef Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>
      ConstEigenMatrixMap;
  typedef Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>
      EigenMatrixMap;
  typedef Eigen::Map<Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>>
      EigenIndexMatrixMap;
  T *tensor_in = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(tensor_in);
  T *tensor_out = reinterpret_cast<T *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(tensor_out);
  T *out_backprop = reinterpret_cast<T *>(inputs[2]->addr);
  MS_EXCEPTION_IF_NULL(out_backprop);
  int64_t *height_seq_tensor = reinterpret_cast<int64_t *>(inputs[3]->addr);
  MS_EXCEPTION_IF_NULL(height_seq_tensor);
  int64_t *width_seq_tensor = reinterpret_cast<int64_t *>(inputs[4]->addr);
  MS_EXCEPTION_IF_NULL(width_seq_tensor);  
  T *output = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output);
  auto tensor_in_shape = AnfAlgo::GetInputDeviceShape(node_, 0);   
  if(tensor_in_shape.size() != 4){
    MS_LOG(EXCEPTION) << "orig_input should be a tensor of rank 4.";
  }
  auto tensor_out_shape = AnfAlgo::GetInputDeviceShape(node_, 1);
  if(tensor_out_shape.size() != 4){
    MS_LOG(EXCEPTION) << "orig_output should be a tensor of rank 4.";
  }
  int tensor_in_num = inputs[0]->size / sizeof(T);
  int tensor_out_num = inputs[1]->size / sizeof(T);
  std::vector<T> tensor_out_dup(tensor_out_num);
  std::vector<int64_t> tensor_out_arg_max(tensor_out_num);
  for (int i = 0; i < tensor_out_num; i++) {
    tensor_out_dup[i] = std::numeric_limits<T>::lowest();
    tensor_out_arg_max[i] = -1;
  }
  // Find arg_max for each tensor_out
  ConstEigenMatrixMap tensor_in_mat(
      reinterpret_cast<T *>(tensor_in), tensor_in_shape[3],
      tensor_in_shape[2] * tensor_in_shape[1] * tensor_in_shape[0]);
  EigenMatrixMap tensor_out_dup_mat(
      tensor_out_dup.data(), tensor_out_shape[3],
      tensor_out_shape[2] * tensor_out_shape[1] * tensor_out_shape[0]);
  EigenIndexMatrixMap tensor_out_arg_max_mat(
      tensor_out_arg_max.data(), tensor_out_shape[3],
      tensor_out_shape[2] * tensor_out_shape[1] * tensor_out_shape[0]);
  auto height_seq_tensor_shape = AnfAlgo::GetInputDeviceShape(node_, 3);
  auto width_seq_tensor_shape = AnfAlgo::GetInputDeviceShape(node_, 4);
  /**
   * Now walk through the process of fractional max pooling again.
   * For both input and output,
   * 0: batch
   * 1: height / row
   * 2: width / col
   * 3: depth / channel 
   */
  if (tensor_in_num < kParallelDataNum) {
    const int64_t height_max = tensor_in_shape[1] - 1;
    const int64_t width_max = tensor_in_shape[2] - 1;
    for (size_t b = 0; b < tensor_in_shape[0]; ++b) {
      // height sequence.
      int64_t height_seq_tensor_num = inputs[3]->size / sizeof(int64_t);
      for (int hs = 0; hs < height_seq_tensor_num - 1; ++hs) {
        // height start and end.
        const int64_t height_start = *(height_seq_tensor + hs);
        int64_t height_end = overlapping_
                                 ? *(height_seq_tensor + hs + 1)
                                 : *(height_seq_tensor + hs + 1) - 1;
        height_end = std::min(height_end, height_max);
        int64_t width_seq_tensor_num = inputs[4]->size / sizeof(int64_t);
        // width sequence.
        for (int ws = 0; ws < width_seq_tensor_num - 1; ++ws) {
          const int64_t out_index =
              (b * tensor_out_shape[1] + hs) * tensor_out_shape[2] + ws;
          // width start and end.
          const int64_t width_start = *(width_seq_tensor + ws);
          int64_t width_end = overlapping_
                                  ? *(width_seq_tensor + ws + 1)
                                  : *(width_seq_tensor + ws + 1) - 1;
          width_end = std::min(width_end, width_max);
          for (int64_t h = height_start; h <= height_end; ++h) {
            for (int64_t w = width_start; w <= width_end; ++w) {
              const int64_t in_index =
                  (b * tensor_in_shape[1] + h) * tensor_in_shape[2] + w;
              // Walk through each channel (depth).
              for (size_t d = 0; d < tensor_in_shape[3]; ++d) {
                const T &input_ref = tensor_in_mat.coeffRef(d, in_index);
                T &output_ref = tensor_out_dup_mat.coeffRef(d, out_index);
                int64_t &out_arg_max_ref =
                    tensor_out_arg_max_mat.coeffRef(d, out_index);
                if (output_ref < input_ref ||
                    out_arg_max_ref == kInvalidMaxPoolingIndex) {
                  output_ref = input_ref;
                  int input_offset = in_index * tensor_in_shape[3] + d;
                  out_arg_max_ref = input_offset;
                }
              }
            }
          }
        }
      }
    }
  } else{
    int64_t height_seq_tensor_num = (inputs[3]->size / sizeof(int64_t)) -1;
    const int64_t height_max = tensor_in_shape[1] - 1;
    const int64_t width_max = tensor_in_shape[2] - 1;
    for (size_t b = 0; b < tensor_in_shape[0]; ++b) {
      // height sequence.
      auto shard_fractional_max_pool_grad = [&](size_t start, size_t end) {
        for (size_t hs = start; hs < end; ++hs) {
          // height start and end.
          const int64_t height_start = *(height_seq_tensor + hs);
          int64_t height_end = overlapping_
                                  ? *(height_seq_tensor + hs + 1)
                                  : *(height_seq_tensor + hs + 1) - 1;
          height_end = std::min(height_end, height_max);
          int64_t width_seq_tensor_num = inputs[4]->size / sizeof(int64_t);
          // width sequence.
          for (int ws = 0; ws < width_seq_tensor_num - 1; ++ws) {
            const int64_t out_index =
                (b * tensor_out_shape[1] + hs) * tensor_out_shape[2] + ws;
            // width start and end.
            const int64_t width_start = *(width_seq_tensor + ws);
            int64_t width_end = overlapping_
                                    ? *(width_seq_tensor + ws + 1)
                                    : *(width_seq_tensor + ws + 1) - 1;
            width_end = std::min(width_end, width_max);
            for (int64_t h = height_start; h <= height_end; ++h) {
              for (int64_t w = width_start; w <= width_end; ++w) {
                const int64_t in_index =
                    (b * tensor_in_shape[1] + h) * tensor_in_shape[2] + w;
                // Walk through each channel (depth).
                for (size_t d = 0; d < tensor_in_shape[3]; ++d) {
                  const T &input_ref = tensor_in_mat.coeffRef(d, in_index);
                  T &output_ref = tensor_out_dup_mat.coeffRef(d, out_index);
                  int64_t &out_arg_max_ref =
                      tensor_out_arg_max_mat.coeffRef(d, out_index);
                  if (output_ref < input_ref ||
                      out_arg_max_ref == kInvalidMaxPoolingIndex) {
                    output_ref = input_ref;
                    int input_offset = in_index * tensor_in_shape[3] + d;
                    out_arg_max_ref = input_offset;                                  
                  }
                }
              }
            }
          }
        }
      };
      CPUKernelUtils::ParallelFor(shard_fractional_max_pool_grad, height_seq_tensor_num);
    }
  }
  for (int i = 0; i < tensor_in_num; i++) {
    *(output + i) = 0;
  }
  int num_total_outputs = inputs[2]->size / sizeof(T);
  int num_total_inputs = outputs[0]->size / sizeof(T);
  for (int index = 0; index < num_total_outputs; ++index) {
    int input_backprop_index = tensor_out_arg_max[index];
    if(input_backprop_index < 0 || input_backprop_index >= num_total_inputs)
      MS_LOG(EXCEPTION) << "Invalid input backprop index:["<< input_backprop_index <<
      "], The maximum number of output is: [" << num_total_inputs <<"].";
    *(output + input_backprop_index) += *(out_backprop + index);
  }
}

}//namespace kernel
}//namespace mindspore