/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_DISTRIBUTION_COLLECTIVE_INIT_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_DISTRIBUTION_COLLECTIVE_INIT_H_

#include <dlfcn.h>
#include <vector>
#include <string>

namespace mindspore {
namespace device {
namespace gpu {
using InitMPI = void (*)();
using InitNCCLComm = void (*)();
using GetLocalRankId = int (*)();
using CreateCommGroupFunc = bool (*)(const std::string &, const std::vector<unsigned int> &);
using GetRankIDByGroupFunc = int (*)(const std::string &);
using GetGroupSizeFunc = int (*)(const std::string &);
using DestroyGroupFunc = bool (*)(const std::string &);

class CollectiveInitializer {
 public:
  CollectiveInitializer(CollectiveInitializer const &) = delete;
  CollectiveInitializer &operator=(const CollectiveInitializer &) = delete;
  static CollectiveInitializer &instance();
  bool collective_inited() const;
  const void *collective_handle() const;

  // Initialize and finalize collective handler.
  static void InitCollective();
  static void FinalizeCollective();

  // Dynamically load shared library of libgpu_collective.so.
  void DynamicLoadCollectiveLib();

  // The methods below are the capsulation for APIs of collective operations for MPI and MindSpore Cluster.
  // Return local rank id of this process. Used as device id.
  uint32_t local_rank_id();
  // Create communication group. This will call MPI or MindSpore Cluster and NCCL APIs.
  bool CreateCommGroup(const std::string &group_name, const std::vector<unsigned int> &ranks);
  // Get this process's rank id in the specified group.
  uint32_t GetRankIDByGroup(const std::string &group_name);
  // Get the group size for the specified group.
  uint32_t GetGroupSize(const std::string &group_name);
  // Destroy the specified group.
  bool DestroyGroup(const std::string &group_name);

 private:
  CollectiveInitializer() : use_mpi_(false), collective_inited_(false), collective_handle_(nullptr) {}
  ~CollectiveInitializer() = default;

  bool use_mpi_;
  bool collective_inited_;
  void *collective_handle_;
};
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_DISTRIBUTION_COLLECTIVE_INIT_H_
