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

#ifdef ENABLE_MPI

#include "backend/kernel_compiler/cpu/allreduce_cpu_kernel.h"

#include <set>

#include "runtime/device/cpu/mpi/mpi_interface.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kAllReduceInputsNum = 1;
constexpr size_t kAllReduceOutputsNum = 1;
}  // namespace

void AllReduceCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  group_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, GROUP);
  reduce_type_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, OP);
  static const std::set<std::string> kValidReduceOp = {"sum", "max", "min", "prod"};
  if (kValidReduceOp.find(reduce_type_) == kValidReduceOp.end()) {
    MS_LOG(EXCEPTION) << " AllReduce only support sum, max, min, and prod, but got " << reduce_type_;
  }
}

bool AllReduceCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                                const std::vector<kernel::AddressPtr> &outputs) {
  auto *input_addr = reinterpret_cast<float *>(inputs[0]->addr);
  auto *output_addr = reinterpret_cast<float *>(outputs[0]->addr);
  auto input_data_num = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    input_data_num += inputs[i]->size / sizeof(float);
  }
  bool ret = MPIAllReduce(input_addr, output_addr, ranks_group_, input_data_num, reduce_type_);
  return ret;
}
}  // namespace kernel
}  // namespace mindspore

#endif  // ENABLE_MPI