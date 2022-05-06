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

#include "plugin/device/cpu/kernel/population_count_cpu_kernel.h"
#include <algorithm>
#include <bitset>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kPopulationCountInputsNum = 1;
constexpr size_t kPopulationCountOutputsNum = 1;
constexpr size_t k8bits = 8;

size_t GetTensorLen(const std::vector<size_t> &shape) {
  size_t len = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    len *= shape[i];
  }
  return len;
}
}  // namespace

void PopulationCountCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  input_shape_ = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  output_shape_ = common::AnfAlgo::GetOutputInferShape(kernel_node, 0);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool PopulationCountCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPopulationCountInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPopulationCountOutputsNum, kernel_name_);
  if (dtype_ == kNumberTypeInt16) {
    LaunchKernel<int16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt16) {
    LaunchKernel<uint16_t>(inputs, outputs);
  }
  return true;
}

template <typename T>
void PopulationCountCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                               const std::vector<AddressPtr> &outputs) {
  auto *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto *output_addr = reinterpret_cast<uint8_t *>(outputs[0]->addr);

  size_t output_tensor_len = GetTensorLen(output_shape_);
  auto ret = memset_s(output_addr, output_tensor_len * sizeof(uint8_t), 0x00, output_tensor_len * sizeof(uint8_t));
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', memset 'output' failed. Error no: " << ret;
  }

  std::vector<common::Task> tasks;
  tasks.reserve(output_tensor_len);
  for (size_t i = 0; i < output_tensor_len; ++i) {
    (void)tasks.emplace_back([this, i, input_addr, output_addr]() {
      T x = input_addr[i];
      std::bitset<k8bits * sizeof(T)> bits(x);
      // This truncated cast is safe since the return value of the function count() will not be more than 2^8-1.
      output_addr[i] = uint8_t(bits.count());
      return common::SUCCESS;
    });
  }
  ParallelLaunch(tasks);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, PopulationCount, PopulationCountCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
