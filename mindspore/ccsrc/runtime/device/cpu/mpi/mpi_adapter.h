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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_CPU_MPI_MPI_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_CPU_MPI_MPI_ADAPTER_H_
#include <mpi.h>
#include <vector>
#include <map>
#include <string>
#include <mutex>
#include <memory>

namespace mindspore {
namespace device {
namespace cpu {
class MPIAdapter {
 public:
  static MPIAdapter &Instance();
  int GetRankId() const { return rank_id_; }
  int GetRankSize() const { return rank_size_; }

  bool ReduceScatter(const float *input, float *output, const std::vector<int> &ranks_group, size_t data_num,
                     const std::string &op_type);
  bool ReduceScatterOverwriteInput(float *input, const std::vector<int> &ranks_group, size_t in_data_num,
                                   size_t output_size, const std::string &op_type, float *output);
  bool AllGather(const float *input, float *output, const std::vector<int> &ranks_group, size_t data_num);
  bool AllReduce(const void *input, void *output, const std::string &group, size_t data_num,
                 const std::string &data_type, const std::string &op_type);

 private:
  MPIAdapter();
  ~MPIAdapter();

  void Init();
  MPI_Group AddGroup(const std::vector<int> &ranks);

  MPI_Group comm_group_world_;
  // key:ranks group, value: mpi group
  std::map<std::vector<int>, MPI_Group> ranks_group_;
  std::map<std::string, std::vector<int>> group_name_to_ranks_;
  std::mutex group_mutex_;
  int rank_id_{-1};
  int rank_size_{0};
};
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_CPU_MPI_MPI_ADAPTER_H_
