/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "runtime/device/cpu/mpi/mpi_export.h"
#include <vector>
#include "runtime/device/cpu/mpi/mpi_adapter.h"

extern "C" {
void PluginMPIInit() { (void)mindspore::device::cpu::MPIAdapter::Instance(); }

int PluginGetMPIRankId() {
  auto &inst = mindspore::device::cpu::MPIAdapter::Instance();
  return inst.GetRankId();
}

int PluginGetMPIRankSize() {
  auto &inst = mindspore::device::cpu::MPIAdapter::Instance();
  return inst.GetRankSize();
}

bool PluginMPIReduceScatter(const float *input, float *output, const std::vector<int> &ranks_group, size_t data_num,
                            const std::string &op_type) {
  auto &inst = mindspore::device::cpu::MPIAdapter::Instance();
  return inst.ReduceScatter(input, output, ranks_group, data_num, op_type);
}

bool PluginMPIReduceScatterOverwriteInput(float *input, const std::vector<int> &ranks_group, size_t in_data_num,
                                          size_t output_size, const std::string &op_type, float *output) {
  auto &inst = mindspore::device::cpu::MPIAdapter::Instance();
  return inst.ReduceScatterOverwriteInput(input, ranks_group, in_data_num, output_size, op_type, output);
}

bool PluginMPIAllGather(const float *input, float *output, const std::vector<int> &ranks_group, size_t data_num) {
  auto &inst = mindspore::device::cpu::MPIAdapter::Instance();
  return inst.AllGather(input, output, ranks_group, data_num);
}

bool PluginMPIAllReduce(const void *input, void *output, const std::string &ranks_group, size_t data_num,
                        const std::string &data_type, const std::string &op_type) {
  auto &inst = mindspore::device::cpu::MPIAdapter::Instance();
  return inst.AllReduce(input, output, ranks_group, data_num, data_type, op_type);
}
}  // extern "C"
