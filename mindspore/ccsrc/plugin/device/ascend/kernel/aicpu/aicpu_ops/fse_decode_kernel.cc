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
#include "plugin/device/ascend/kernel/aicpu/aicpu_ops/fse_decode_kernel.h"
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <thread>
#include "proto/aicpu_tensor.pb.h"
#include "aicpu_sharder/aicpu_sharder.h"

namespace aicpu {
namespace {
// constexpr size_t kFSEDecodeOutputShapeRank = 2;

std::vector<int64_t> GetShape(const ::aicpuops::TensorShape &shape) {
  std::vector<int64_t> res;
  for (int i = 0; i < shape.dim_size(); ++i) {
    res.push_back(shape.dim(i).size());
  }
  return res;
}
}  // namespace
bool FSEDecodeKernel::CheckParams() { return true; }

uint64_t FSEDecodeKernel::Pop(const uint64_t *chunks, uint8_t bit_count) {
  const int kMaxBitCount = 64;
  uint64_t right = curr_chunk_ >> static_cast<size_t>(kMaxBitCount - curr_bit_count_);
  uint64_t res = right & ((1u << bit_count) - 1);
  curr_bit_count_ -= static_cast<int8_t>(bit_count);
  if (curr_bit_count_ > 0) {
    return res;
  }
  if (curr_bit_count_ == 0) {
    if (curr_chunk_index_ > -1) {
      curr_bit_count_ = kMaxBitCount;
      curr_chunk_ = chunks[curr_chunk_index_--];
    }
    return res;
  }
  curr_bit_count_ += static_cast<int8_t>(bit_count);
  curr_chunk_ = chunks[curr_chunk_index_--];
  right |= (curr_chunk_ & ((1u << (static_cast<int8_t>(bit_count) - curr_bit_count_)) - 1)) << curr_bit_count_;
  curr_bit_count_ = kMaxBitCount - (static_cast<int8_t>(bit_count) - curr_bit_count_);
  return right;
}

void FSEDecodeKernel::FixedBitFloatDequantTask() {
  uint64_t *chunks = reinterpret_cast<uint64_t *>(io_addrs_[0]);
  uint16_t *states_table = reinterpret_cast<uint16_t *>(io_addrs_[1]);
  uint8_t *bit_count_table = reinterpret_cast<uint8_t *>(io_addrs_[2]);
  uint16_t *symbol_table = reinterpret_cast<uint16_t *>(io_addrs_[3]);
  float *centroids = reinterpret_cast<float *>(io_addrs_[4]);
  float *output = reinterpret_cast<float *>(io_addrs_[5]);

  int out_count = std::accumulate(output_shape_.begin(), output_shape_.end(), 1, std::multiplies<int64_t>());
  uint64_t state = Pop(chunks, table_log_);
  while ((curr_chunk_index_ >= 0) || (bit_count_table[state] == 0) || (curr_bit_count_ > 0)) {
    if (out_count == 0) {
      return;
    }
    output[--out_count] = static_cast<float>(centroids[symbol_table[state]]);
    // state = newStateBaseline + rest
    state = states_table[state] + Pop(chunks, bit_count_table[state]);
  }
}

void FSEDecodeKernel::FixedBitHalfDequantTask() {
  uint64_t *chunks = reinterpret_cast<uint64_t *>(io_addrs_[0]);
  uint16_t *states_table = reinterpret_cast<uint16_t *>(io_addrs_[1]);
  uint8_t *bit_count_table = reinterpret_cast<uint8_t *>(io_addrs_[2]);
  uint16_t *symbol_table = reinterpret_cast<uint16_t *>(io_addrs_[3]);
  float *centroids = reinterpret_cast<float *>(io_addrs_[4]);
  Eigen::half *output = reinterpret_cast<Eigen::half *>(io_addrs_[5]);

  int out_count = std::accumulate(output_shape_.begin(), output_shape_.end(), 1, std::multiplies<int64_t>());
  uint64_t state = Pop(chunks, table_log_);
  while ((curr_chunk_index_ >= 0) || (bit_count_table[state] == 0) || (curr_bit_count_ > 0)) {
    if (out_count == 0) {
      return;
    }
    output[--out_count] = static_cast<Eigen::half>(centroids[symbol_table[state]]);
    // state = newStateBaseline + rest
    state = states_table[state] + Pop(chunks, bit_count_table[state]);
  }
}

uint32_t FSEDecodeKernel::FSEDecodeTask() {
  if (io_addrs_.empty() || io_addrs_.size() != 6) {
    return kAicpuKernelStateFailed;
  }
  if (dst_type_ == 43) {
    FixedBitFloatDequantTask();
  } else if (dst_type_ == 42) {
    FixedBitHalfDequantTask();
  } else {
    return kAicpuKernelStateInvalid;
  }
  return kAicpuKernelStateSucess;
}

uint32_t FSEDecodeKernel::ParseKernelParam() {
  ::google::protobuf::Map<::std::string, ::aicpuops::AttrValue> attrs = node_def_.attrs();
  // get value of attr axis
  dst_type_ = attrs["dst_t"].i();
  curr_chunk_ = attrs["curr_chunk"].i();
  curr_chunk_index_ = attrs["curr_chunk_index"].i();
  curr_bit_count_ = attrs["curr_bit_count"].i();
  table_log_ = attrs["table_log"].i();

  // get input tensors shape
  if (node_def_.inputs_size() != 5) {
    AICPU_LOGE("For 'FSEDecode', input tensor number must be 1, but got %d", node_def_.inputs_size());
    return kAicpuKernelStateInvalid;
  }
//  aicpuops::Tensor input_tensor = node_def_.inputs(0);
//  input_shapes_ = GetShape(input_tensor.tensor_shape());
//  quant_param_size_ = node_def_.inputs(1).tensor_shape().dim(0).size();

  // get output tensor shape
  if (node_def_.outputs_size() != 1) {
    AICPU_LOGE("For 'FSEDecode', output tensor number must be 1, but got %d", node_def_.outputs_size());
    return kAicpuKernelStateInvalid;
  }
    aicpuops::Tensor output_tensor = node_def_.outputs(0);
    output_shape_ = GetShape(output_tensor.tensor_shape());

  return kAicpuKernelStateSucess;
}

uint32_t FSEDecodeKernel::DoCompute() {
  return FSEDecodeTask();
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t FSEDecode(void *param) {
  aicpu::FSEDecodeKernel fse_decode_kernel;
  return fse_decode_kernel.Compute(param);
}
}
