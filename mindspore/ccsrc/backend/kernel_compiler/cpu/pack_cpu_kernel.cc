/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/cpu/pack_cpu_kernel.h"
#include <common/thread_pool.h>
#include <algorithm>

namespace mindspore {
namespace kernel {
template <typename T>
PackCpuFwdKernel<T>::PackCpuFwdKernel()
    : axis_(0), input_num_(1), output_size_(0), dims_behind_axis_(1), inputs_host_(nullptr) {}

template <typename T>
void PackCpuFwdKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  axis_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, AXIS);
  input_num_ = AnfAlgo::GetInputTensorNum(kernel_node);

  if (axis_ < 0) {
    auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    axis_ += (SizeToInt(input_shape.size()) + 1);
  }

  // calculate elements while dim >= axis
  auto first_input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  for (size_t i = IntToSize(axis_); i < first_input_shape.size(); i++) {
    dims_behind_axis_ *= first_input_shape[i];
  }

  auto output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  output_size_ = 1;
  for (size_t i = 0; i < output_shape.size(); i++) {
    output_size_ *= output_shape[i];
  }

  if (output_size_ <= 0) {
    MS_LOG(EXCEPTION) << "Unsupported Shape";
  }
}

template <typename T>
bool PackCpuFwdKernel<T>::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                 const std::vector<AddressPtr> &outputs) {
  if (!CheckParam(outputs)) {
    return false;
  }
  auto output = reinterpret_cast<T *>(outputs[0]->addr);

  inputs_host_ = std::make_unique<T *[]>(input_num_);
  for (size_t i = 0; i < inputs.size(); i++) {
    inputs_host_[i] = reinterpret_cast<T *>(inputs[i]->addr);
  }

  // multi-threading using default thread pool
  size_t count = output_size_;
  size_t maxThreadNum = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  const float blockSize = 128.0;
  size_t threadNum = count < blockSize * maxThreadNum ? std::ceil(count / blockSize) : maxThreadNum;
  std::vector<common::Task> tasks;
  size_t start = 0;
  size_t step = (count + threadNum - 1) / threadNum;

  while (start < count) {
    size_t end = (start + step) > count ? count : start - step;
    auto unitTask = [&, start, end]() {
      for (size_t pos = start; pos < end; ++pos) {
        size_t cur_input_index = pos / dims_behind_axis_ % input_num_;
        size_t cycle_len = input_num_ * dims_behind_axis_;
        size_t local_index = pos / cycle_len * dims_behind_axis_ + pos % cycle_len % dims_behind_axis_;
        output[pos] = inputs_host_[cur_input_index][local_index];
      }
      return common::SUCCESS;
    };
    tasks.emplace_back(unitTask);
    start += step;
  }
  common::ThreadPool::GetInstance().SyncRun(tasks);
  return true;
}

template <typename T>
bool PackCpuFwdKernel<T>::CheckParam(const std::vector<AddressPtr> &outputs) {
  if (outputs.size() != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << outputs.size() << ", but PackGpuFwdKernel needs 1 output.";
    return false;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
