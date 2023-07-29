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
#include "./generate_eod_mask_kernels.h"
#include <Eigen/Dense>
#include <map>
#include <thread>
#include <numeric>
#include <vector>
#include <functional>
#include "common/atomic_op.h"
#include "aicpu_sharder/aicpu_sharder.h"
#include "proto/aicpu_tensor.pb.h"

namespace aicpu {
namespace {
constexpr auto kInputSize = 1;
constexpr auto kInputIdsShape = 2;
constexpr auto kAddressSize = 3;
constexpr auto kDim0 = 0;
constexpr auto kDim1 = 1;
constexpr auto kDim2 = 2;
constexpr auto kDim3 = 3;

template <typename T>
static uint32_t GenerateTril(T *output, uint32_t batch_size, uint32_t seq_length) {
  auto shard_generate_tril = [&](size_t start, size_t end) {
    size_t x = seq_length * seq_length;
    for (size_t i = start; i <= end; ++i) {
      for (size_t j = 0; j < seq_length; ++j) {
        for (size_t k = 0; k < j + 1; ++k) {
          output[i * x + j * seq_length + k] = 1;
        }
      }
    }
  };
  const int64_t total_size = batch_size;
  const int64_t per_unit_size = total_size / std::thread::hardware_concurrency();
  ParallelFor(batch_size, per_unit_size, shard_generate_tril);
  return kAicpuKernelStateSucess;
}

template <typename T>
static uint32_t GenerateEodMaskOp(const T *input_ids, T *input_position, T *output, uint32_t batch_size,
                                  uint32_t seq_length) {
  auto shard_generate_eod_mask = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
      T sub = 0;
      T pre_sub = 0;
      for (size_t index = 0; index < seq_length; ++index) {
        size_t sub_index = i * seq_length + index;
        if (input_ids[sub_index] == 0) {
          pre_sub = sub;
          sub = input_position[sub_index] + 1;
          // replace here with memset?
          size_t seq_n2 = seq_length * seq_length;
          for (size_t k = index + 1; k < seq_length; ++k) {
            for (size_t m = 0; m < index + 1; ++m) {
              output[i * seq_n2 + k * seq_length + m] = 0;
            }
          }
          input_position[sub_index] = index - pre_sub;
        } else {
          input_position[sub_index] = index - sub;
        }
      }
    }
  };

  const int64_t per_unit_size = batch_size / std::thread::hardware_concurrency();
  ParallelFor(batch_size, per_unit_size, shard_generate_eod_mask);
  return kAicpuKernelStateSucess;
}
}  // namespace

template <typename T>
uint32_t GenerateEodMaskKernel::GenerateEodMaskTask() {
  if (io_addrs_.size() != kAddressSize) {
    AICPU_LOGE("GenerateEodMaskKernel's address is invalid");
    return kAicpuKernelStateFailed;
  }
  T *input_id = reinterpret_cast<T *>(io_addrs_[kDim1]);
  T *position_id = reinterpret_cast<T *>(io_addrs_[kDim2]);
  T *output = reinterpret_cast<T *>(io_addrs_[kDim3]);

  int64_t output_size =
    std::accumulate(output_shape_.begin(), output_shape_.end(), 1, std::multiplies<int64_t>()) * sizeof(T);

  if (memset_s(output, output_size, 0x0, output_size) != EOK) {
    AICPU_LOGE("memset_s failed!");
    return kAicpuKernelStateFailed;
  }
  return GenerateEodMaskOp(input_id, position_id, output, batch_size_, seq_length_);
}

uint32_t GenerateEodMaskKernel::ParseKernelParam() {
  // input id
  aicpuops::Tensor input_tensor = node_def_.inputs(kDim0);
  const auto &input_shape = input_tensor.tensor_shape();
  input_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  for (int i = 0; i < input_shape.dim_size(); ++i) {
    (void)input_shape_.emplace_back(input_shape.dim(i).size());
  }

  if (node_def_.inputs().size() != kInputSize) {
    AICPU_LOGE("the input number should be %s!", kInputSize);
    return kAicpuKernelStateInvalid;
  }

  if (input_shape_.size() != kInputIdsShape) {
    AICPU_LOGE("the shape of input_shape should be %s!", kInputIdsShape);
    return kAicpuKernelStateInvalid;
  }
  batch_size_ = input_shape_[0];
  seq_length_ = input_shape_[1];

  // position id output
  aicpuops::Tensor position_id_tensor = node_def_.outputs(kDim0);
  position_id_type_ = static_cast<aicpuops::DataType>(position_id_tensor.tensor_type());
  const auto &position_id_shape = position_id_tensor.tensor_shape();
  for (int i = 0; i < position_id_shape.dim_size(); ++i) {
    (void)position_id_shape_.emplace_back(position_id_shape.dim(i).size());
  }

  // attention mask output
  aicpuops::Tensor output_tensor = node_def_.outputs(kDim1);
  const auto &output_shape = output_tensor.tensor_shape();
  for (int i = 0; i < output_shape.dim_size(); ++i) {
    (void)output_shape_.emplace_back(output_shape.dim(i).size());
  }

  if (input_type_ != position_id_type_) {
    AICPU_LOGE("the dtype of input_ids and position_id should be same!");
    return kAicpuKernelStateInvalid;
  }

  return kAicpuKernelStateSucess;
}

uint32_t GenerateEodMaskKernel::DoCompute() {
  std::map<aicpuops::DataType, std::function<uint32_t()>> calls;
  // index int32
  calls[aicpuops::DataType::MS_INT32] = std::bind(&GenerateEodMaskKernel::GenerateEodMaskTask<uint32_t>, this);
  calls[aicpuops::DataType::MS_INT64] = std::bind(&GenerateEodMaskKernel::GenerateEodMaskTask<uint64_t>, this);

  if (calls.find(input_type_) == calls.end()) {
    AICPU_LOGE("GenerateEodMask op don't support input_ids tensor types: %s", typeid(input_type_).name());
    return kAicpuKernelStateFailed;
  }
  return calls[input_type_]();
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t GenerateEodMask(void *param) {
  aicpu::GenerateEodMaskKernel generate_eod_mask_kernel;
  return generate_eod_mask_kernel.Compute(param);
}
}
