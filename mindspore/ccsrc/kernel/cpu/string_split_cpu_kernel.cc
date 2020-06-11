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

#include "kernel/cpu/string_split_cpu_kernel.h"
#include "device/cpu/cpu_device_address.h"
#include "ir/primitive.h"

namespace mindspore {
namespace kernel {
void StringSplitCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  MS_LOG(ERROR) << "Init.";
}

bool StringSplitCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                            const std::vector<kernel::AddressPtr> & /*workspace*/,
                            const std::vector<kernel::AddressPtr> &outputs) {
  //auto input_addr = reinterpret_cast<float *>(inputs[0]->addr);
  //auto output_addr = reinterpret_cast<float *>(outputs[0]->addr);

  MS_LOG(ERROR) << "Launch.";
  return true;
}

void StringSplitCPUKernel::CheckParam(const CNodePtr &kernel_node) const {
  
}
}  // namespace kernel
}  // namespace mindspore
