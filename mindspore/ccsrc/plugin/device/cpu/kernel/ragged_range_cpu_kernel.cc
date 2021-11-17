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

#include "plugin/device/cpu/kernel/ragged_range_cpu_kernel.h"
#include <vector>
#include <cmath>
#include <type_traits>
#include <memory>
#include <functional>
#include "plugin/device/cpu/kernel/nnacl/errorcode.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kOutputNum = 2;
const uint32_t kInputNum = 3;
constexpr int64_t kParallelDataNums = 16 * 1024;
}  // namespace
template <typename T, typename TSPLITS>
void RaggedRangeCPUKernel<T, TSPLITS>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  auto starts_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  auto starts_type =  AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  int32_t starts_dim = starts_shape.size();
  auto limits_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  auto limits_type =  AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  int32_t limits_dim = limits_shape.size();
  auto deltas_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
  auto deltas_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 2);
  int32_t deltas_dim = deltas_shape.size();
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  if (input_num != kInputNum) {
    MS_LOG(EXCEPTION) << "Input number is :" << input_num << ", but RaggedRangeCpuKernel needs 3 inputs.";
  }
  if (output_num != kOutputNum) {
    MS_LOG(EXCEPTION) << "Output number is :" << output_num << ", but RaggedRangeCpuKernel needs 2 output.";
  }
  if (starts_dim > 1) {
    MS_LOG(EXCEPTION) << "starts must be a scalar or vector.";
  }
  if (limits_dim > 1) {
    MS_LOG(EXCEPTION) << "limits must be a scalar or vector.";
  }
  if (deltas_dim > 1) {
    MS_LOG(EXCEPTION) << "deltas must be a scalar or vector.";
  }
  broadcast_starts = starts_dim == 0;
  broadcast_limits = limits_dim == 0;
  broadcast_deltas = deltas_dim == 0;
  if (!broadcast_starts)
    in_sizes.push_back(starts_shape[0]);
  if (!broadcast_limits)
    in_sizes.push_back(limits_shape[0]);
  if (!broadcast_deltas)
    in_sizes.push_back(deltas_shape[0]);
  for (size_t i = 1; i < in_sizes.size(); ++i) {
    if (in_sizes[i] != in_sizes[i - 1]) {
      MS_LOG(EXCEPTION) << "starts, limits, and deltas must have the same shape.";
    }
  }
  inputs_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  if (starts_type != limits_type || starts_type != deltas_type || limits_type != deltas_type) {
    MS_LOG(EXCEPTION) << "starts, limits and deltas must have the same type.";
  }
}
template <typename T, typename TSPLITS>
bool RaggedRangeCPUKernel<T, TSPLITS>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                              const std::vector<kernel::AddressPtr> &workspace,
                                              const std::vector<kernel::AddressPtr> &outputs) {
  int nrows = in_sizes.empty() ? 1 : in_sizes[0];
  bool result = RaggedRangeCPUKernel<T, TSPLITS>::RaggedRangeLaunch(nrows, inputs, broadcast_starts, broadcast_limits,
                                                      broadcast_deltas, outputs);
  if (result == false) {
    MS_LOG(EXCEPTION) << "RaggedRange kernel compute failed.";
  }
  return true;
}
template <typename T, typename TSPLITS>
bool RaggedRangeCPUKernel<T, TSPLITS>::RaggedRangeLaunch(const int nrows, const std::vector<kernel::AddressPtr> &inputs,
                                                   bool broadcast_starts, bool broadcast_limits, bool broadcast_deltas,
                                                   const std::vector<kernel::AddressPtr> &outputs) {
  T *starts_addr = reinterpret_cast<T *>(inputs[0]->addr);
  T *limits_addr = reinterpret_cast<T *>(inputs[1]->addr);
  T *deltas_addr = reinterpret_cast<T *>(inputs[2]->addr);
  TSPLITS *rt_nested_splits_addr = reinterpret_cast<TSPLITS *>(outputs[0]->addr);
  rt_nested_splits_addr[0] = 0;
  for (int row = 0; row < nrows; ++row) {
    T start = broadcast_starts ? starts_addr[0] : starts_addr[row];
    T limit = broadcast_limits ? limits_addr[0] : limits_addr[row];
    T delta = broadcast_deltas ? deltas_addr[0] : deltas_addr[row];
    if (delta == (T)0) {
    MS_LOG(EXCEPTION) << "Requires delta != 0.";
    }
    rt_nested_splits_addr[row + 1] =
      rt_nested_splits_addr[row] + RaggedRangeCPUKernel<T, TSPLITS>::RangeSize(start, limit, delta);
  }
  T *rt_dense_values_addr = reinterpret_cast<T *>(outputs[1]->addr);
  if (nrows <= kParallelDataNums) {
    int value_index = 0;
    for (int row = 0; row < nrows; ++row) {
      TSPLITS row_size = rt_nested_splits_addr[row + 1] - rt_nested_splits_addr[row];
      T value = broadcast_starts ? starts_addr[0] : starts_addr[row];
      T delta = broadcast_deltas ? deltas_addr[0] : deltas_addr[row];
      for (TSPLITS i = 0; i < row_size; ++i) {
        rt_dense_values_addr[value_index++] = value;
        value += delta;
      }
    }
  } else {
    auto task = [this, &rt_dense_values_addr, &rt_nested_splits_addr, broadcast_starts, &starts_addr, broadcast_deltas,
                 &deltas_addr](size_t start, size_t end) {
      for (size_t row = start; row < end; row++) {
        TSPLITS row_size = rt_nested_splits_addr[row + 1] - rt_nested_splits_addr[row];
        T value = broadcast_starts ? starts_addr[0] : starts_addr[row];
        T delta = broadcast_deltas ? deltas_addr[0] : deltas_addr[row];
        TSPLITS y_offset = rt_nested_splits_addr[row];
        for (TSPLITS i = 0; i < row_size; ++i) {
          rt_dense_values_addr[y_offset++] = value;
          value += delta;
        }
      }
    };
    CPUKernelUtils::ParallelFor(task, nrows);
  }
  return true;
}
template <typename T, typename TSPLITS>
TSPLITS RaggedRangeCPUKernel<T, TSPLITS>::RangeSize(T start, T limit, T delta) {
  if (((delta > (T)0) && (limit < start)) || ((delta < (T)0) && (limit > start))) {
    return 0;
  }
//  return (std::is_integral<T>::value ? ((std::abs(limit - start) + std::abs(delta) - 1) / std::abs(delta))
//                                   : std::ceil(std::abs((limit - start) / delta)));
  return (std::is_integral<T>::value ? ((std::abs(static_cast<int64_t>(limit) - static_cast<int64_t>(start)) +
    std::abs(static_cast<int64_t>(delta)) - 1) / std::abs(static_cast<int64_t>(delta))) :
      std::ceil(std::abs((static_cast<double>(limit) - static_cast<double>(start)) /
        static_cast<double>(delta))));
}
}  // namespace kernel
}  // namespace mindspore
