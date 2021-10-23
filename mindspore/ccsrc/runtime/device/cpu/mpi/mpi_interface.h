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
#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_CPU_MPI_MPI_INTERFACE_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_CPU_MPI_MPI_INTERFACE_H_
#ifdef ENABLE_MPI
#include <vector>
#include <string>
#include "runtime/device/cpu/mpi/mpi_export.h"

namespace mindspore {
constexpr auto kMPIOpTypeSum = "sum";
constexpr auto kDataTypeFloat = "float";
constexpr auto kDataTypeDouble = "double";
constexpr auto kDataTypeInt = "int";
namespace device {
namespace cpu {
class MpiInterface {
 public:
  static MpiInterface &GetInstance();
  void MPIInit();
  int GetMPIRankId();
  int GetMPIRankSize();
  bool MPIReduceScatter(const float *input, float *output, const std::vector<int> &ranks_group, size_t data_num,
                        const std::string &op_type = kMPIOpTypeSum);
  bool MPIReduceScatterOverwriteInput(float *input, const std::vector<int> &ranks_group, size_t in_data_num,
                                      size_t output_size, const std::string &op_type = kMPIOpTypeSum,
                                      float *output = nullptr);
  bool MPIAllGather(const float *input, float *output, const std::vector<int> &ranks_group, size_t data_num);
  bool MPIAllReduce(const void *input, void *output, const std::string &ranks_group, size_t data_num,
                    const std::string &data_type, const std::string &op_type);

 private:
  MpiInterface();
  ~MpiInterface();

  void *plugin_handle_ = nullptr;
  MPIInitFunObj mpi_init_fun_obj_ = nullptr;
  GetMPIRankIdFunObj get_mpi_rank_id_fun_obj_ = nullptr;
  GetMPIRankSizeFunObj get_mpi_rank_size_fun_obj_ = nullptr;
  MPIReduceScatterFunObj mpi_reduce_scatter_fun_obj_ = nullptr;
  MPIReduceScatterOverwriteInputFunObj mpi_reduce_scatter_overwrite_input_fun_obj_ = nullptr;
  MPIAllGatherFunObj mpi_allgather_fun_obj_ = nullptr;
  MPIAllReduceFunObj mpi_allreduce_fun_obj_ = nullptr;
};
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
#endif  // ENABLE_MPI
#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_CPU_MPI_MPI_INTERFACE_H_
