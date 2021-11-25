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

#include "backend/kernel_compiler/cpu/allreduce_cpu_kernel.h"
#include <type_traits>
#include "runtime/device/cpu/cpu_device_address.h"
#include "runtime/device/cpu/mpi/mpi_interface.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr auto kRanksGroup = "group";
constexpr auto kOpTypeAttrName = "op";
}  // namespace

template <typename T>
AllReduceCPUKernel<T>::AllReduceCPUKernel() : op_type_(kMPIOpTypeSum) {}

template <typename T>
void AllReduceCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  auto primitive = AnfAlgo::GetCNodePrimitive(kernel_node);
  MS_EXCEPTION_IF_NULL(primitive);
  auto op = primitive->GetAttr(kOpTypeAttrName);
  if (op != nullptr) {
    op_type_ = GetValue<std::string>(op);
  }

  auto ranks_group = primitive->GetAttr(kRanksGroup);
  if (ranks_group != nullptr) {
    ranks_group_ = GetValue<std::string>(ranks_group);
  } else {
    MS_LOG(EXCEPTION) << "Miss attribute " << kRanksGroup;
  }
}

template <typename T>
bool AllReduceCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                   const std::vector<kernel::AddressPtr> &,
                                   const std::vector<kernel::AddressPtr> &outputs) {
  string data_type;
  if constexpr (std::is_same_v<T, float>) {
    data_type = kDataTypeFloat;
  } else if constexpr (std::is_same_v<T, double>) {
    data_type = kDataTypeDouble;
  } else if constexpr (std::is_same_v<T, int>) {
    data_type = kDataTypeInt;
  } else {
    MS_LOG(EXCEPTION) << "CPU AllReduce only support float, double and int.";
  }
  auto *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  size_t output_data_num =
    std::accumulate(outputs.begin(), outputs.end(), 0,
                    [](size_t res, const kernel::AddressPtr &out) -> size_t { return res + out->size / sizeof(T); });
  return device::cpu::MpiInterface::GetInstance().MPIAllReduce(input_addr, output_addr, ranks_group_, output_data_num,
                                                               data_type, op_type_);
}
}  // namespace kernel
}  // namespace mindspore
