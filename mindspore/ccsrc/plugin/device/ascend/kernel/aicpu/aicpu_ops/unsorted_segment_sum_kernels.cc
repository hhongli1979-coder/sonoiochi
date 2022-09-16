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

#include "plugin/device/ascend/kernel/aicpu/aicpu_ops/unsorted_segment_sum_kernels.h"
#include <Eigen/Dense>
#include <algorithm>
#include <map>
#include <thread>
#include <numeric>
#include <functional>
#include "utils/convert_utils_base.h"
#include "common/atomic_op.h"
#include "aicpu_sharder/aicpu_sharder.h"
#include "proto/aicpu_tensor.pb.h"

namespace aicpu {
namespace {
const uint32_t input_num = 3;
const uint32_t output_num = 1;
constexpr int64_t kParallelDataNums = 64 * 1024;
constexpr auto kAddressSize = 4;
constexpr auto kDim0 = 0;
constexpr auto kDim1 = 1;
constexpr auto kDim2 = 2;
constexpr auto kDim3 = 3;

template <typename input_t, typename segment_ids_t, typename num_segments_t>
static uint32_t UnsortedSegmentSum(input_t *input_x, segment_ids_t *segmentids, num_segments_t *numsegments,
                                   input_t *output_y, int64_t data_size, int64_t id_size, int64_t reshapesize) {
  if (data_size <= kParallelDataNums) {
    // calculation process
    for (int64_t i = 0; i < id_size; ++i) {
      if (*(segmentids + i) < *numsegments) {
        for (int64_t j = 0; j < reshapesize; ++j) {
          *(output_y + *(segmentids + i) * reshapesize + j) += *(input_x + i * reshapesize + j);
        }
      }
    }
  } else {
    uint32_t min_core_num = 1;
    uint32_t max_core_num = std::max(min_core_num, std::thread::hardware_concurrency() - 2);
    if (max_core_num > reshapesize) {
      max_core_num = reshapesize;
    }
    // calculation process
    auto shard_unsorted_segment_sum = [&](int64_t start, int64_t end) {
      for (int64_t i = 0; i < id_size; ++i) {
        if (*(segmentids + i) < *numsegments) {
          for (int64_t j = start; j < end; ++j) {
            *(output_y + *(segmentids + i) * reshapesize + j) += *(input_x + i * reshapesize + j);
          }
        }
      }
    };
    SharderNonBlock::GetInstance().ParallelFor(reshapesize, reshapesize / max_core_num, shard_unsorted_segment_sum);
  }
  return kAicpuKernelStateSucess;
}
}  // namespace

template <typename input_t, typename segment_ids_t, typename num_segments_t>
uint32_t UnsortedSegmentSumKernel::UnsortedSegmentSumTask() {
  if (io_addrs_.size() != kAddressSize) {
    AICPU_LOGE("UnsortedSegmentSumKernel's address is invalid");
    return kAicpuKernelStateFailed;
  }
  input_t *input_x = reinterpret_cast<input_t *>(io_addrs_[kDim0]);
  segment_ids_t *segmentids = reinterpret_cast<segment_ids_t *>(io_addrs_[kDim1]);
  num_segments_t *numsegments = reinterpret_cast<num_segments_t *>(io_addrs_[kDim2]);
  input_t *output_y = reinterpret_cast<input_t *>(io_addrs_[kDim3]);

  int64_t data_size = std::accumulate(input_x_shape_.begin(), input_x_shape_.end(), 1, std::multiplies<int64_t>());
  int64_t id_size = std::accumulate(segmentids_shape_.begin(), segmentids_shape_.end(), 1, std::multiplies<int64_t>());
  if (id_size <= 0) {
    AICPU_LOGE("segment_ids num elements should be greater than 0");
    return kAicpuKernelStateFailed;
  }

  int64_t reshapesize = data_size / id_size;
  int64_t output_size = std::accumulate(output_shape_.begin(), output_shape_.end(), 1, std::multiplies<int64_t>());
  if (memset_s(output_y, output_size, 0x0, output_size)) {
    AICPU_LOGE("memset_s failed!");
    return kAicpuKernelStateFailed;
  }
  return UnsortedSegmentSum(input_x, segmentids, numsegments, output_y, data_size, id_size, reshapesize);
}

uint32_t UnsortedSegmentSumKernel::ParseKernelParam() {
  if (node_def_.inputs_size() != input_num) {
    AICPU_LOGE("node input size should be [%llu], get [%llu]", input_num, node_def_.inputs_size());
  }
  if (node_def_.outputs_size() != output_num) {
    AICPU_LOGE("node output size should be [%llu], get [%llu]", output_num, node_def_.outputs_size());
  }
  // input_x
  aicpuops::Tensor input_tensor = node_def_.inputs(kDim0);
  input_x_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  const auto &input_x_shape = input_tensor.tensor_shape();
  for (int i = 0; i < input_x_shape.dim_size(); ++i) {
    (void)input_x_shape_.emplace_back(input_x_shape.dim(i).size());
  }

  // segmentids
  input_tensor = node_def_.inputs(kDim1);
  segmentids_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  const auto &segmentids_shape = input_tensor.tensor_shape();
  for (int i = 0; i < segmentids_shape.dim_size(); ++i) {
    (void)segmentids_shape_.emplace_back(segmentids_shape.dim(i).size());
  }

  // numsegments
  input_tensor = node_def_.inputs(kDim2);
  numsegments_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  const auto &numsegments_shape = input_tensor.tensor_shape();
  for (int i = 0; i < numsegments_shape.dim_size(); ++i) {
    (void)numsegments_shape_.emplace_back(numsegments_shape.dim(i).size());
  }

  // output
  aicpuops::Tensor output_tensor = node_def_.outputs(kDim0);
  const auto &output_shape = output_tensor.tensor_shape();
  for (int i = 0; i < output_shape.dim_size(); ++i) {
    (void)output_shape_.emplace_back(output_shape.dim(i).size());
  }

  return kAicpuKernelStateSucess;
}

uint32_t UnsortedSegmentSumKernel::DoCompute() {
  std::map<int, std::map<int, std::map<int, std::function<uint32_t()>>>> calls;
  // index int32
  calls[aicpuops::DataType::MS_FLOAT16][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<Eigen::half, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_FLOAT32][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<float, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_FLOAT64][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<double, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_UINT8][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint8_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_UINT16][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint16_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_UINT32][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint32_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_UINT64][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint64_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_INT8][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int8_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_INT16][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int16_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int32_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int64_t, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_COMPLEX64][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<std::complex<float>, int32_t, int32_t>, this);
  calls[aicpuops::DataType::MS_COMPLEX128][aicpuops::DataType::MS_INT32][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<std::complex<double>, int32_t, int32_t>, this);
  // index int64
  calls[aicpuops::DataType::MS_FLOAT16][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<Eigen::half, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_FLOAT32][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<float, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_FLOAT64][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<double, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_UINT8][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint8_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_UINT16][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint16_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_UINT32][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint32_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_UINT64][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<uint64_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_INT8][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int8_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_INT16][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int16_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT32] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int32_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<int64_t, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_COMPLEX64][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<std::complex<float>, int64_t, int64_t>, this);
  calls[aicpuops::DataType::MS_COMPLEX128][aicpuops::DataType::MS_INT64][aicpuops::DataType::MS_INT64] =
    std::bind(&UnsortedSegmentSumKernel::UnsortedSegmentSumTask<std::complex<double>, int64_t, int64_t>, this);

  return calls[input_x_type_][segmentids_type_][numsegments_type_]();
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t UnsortedSegmentSum(void *param) {
  aicpu::UnsortedSegmentSumKernel unsorted_segment_sum_kernel;
  return unsorted_segment_sum_kernel.Compute(param);
}
}
