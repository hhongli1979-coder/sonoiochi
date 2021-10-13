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

#include "runtime/device/gpu/distribution/collective_init.h"
#include "utils/log_adapter.h"
#include "distributed/cluster/cluster_context.h"

namespace mindspore {
namespace device {
namespace gpu {
CollectiveInitializer &CollectiveInitializer::instance() {
  static CollectiveInitializer instance = {};
  return instance;
}

bool CollectiveInitializer::collective_inited() const { return collective_inited_; }

const void *CollectiveInitializer::collective_handle() const { return collective_handle_; }

void CollectiveInitializer::InitCollective() {
  CollectiveInitializer::instance().DynamicLoadCollectiveLib();

  void *handle = CollectiveInitializer::instance().collective_handle_;
  auto mpi_init_funcptr = reinterpret_cast<InitMPI>(dlsym(handle, "InitMPI"));
  MS_EXCEPTION_IF_NULL(mpi_init_funcptr);
  (*mpi_init_funcptr)();

  CollectiveInitializer::instance().use_mpi_ = true;
}

void CollectiveInitializer::FinalizeCollective() {
  if (CollectiveInitializer::instance().collective_handle_ != nullptr) {
    if (dlclose(CollectiveInitializer::instance().collective_handle_) != 0) {
      MS_LOG(EXCEPTION) << "Closing libgpu_collective.so handle failed.";
    }
  }
  CollectiveInitializer::instance().use_mpi_ = false;
  CollectiveInitializer::instance().collective_inited_ = false;
  CollectiveInitializer::instance().collective_handle_ = nullptr;
}

void CollectiveInitializer::DynamicLoadCollectiveLib() {
  void *handle = dlopen("libgpu_collective.so", RTLD_LAZY);
  if (handle == nullptr) {
    MS_LOG(EXCEPTION)
      << "Loading libgpu_collective.so failed. Many reasons could cause this:\n"
         "1.libgpu_collective.so is not found, please check this MindSpore package is GPU version and built "
         "with distributed feature.\n"
         "2.NCCL is not found or the user-installed NCCL version installed is incompatible: MindSpore "
         "requires NCCL-2.7.6.\n"
         "3.OpenMPI is not found or the user-installed OpenMPI version is incompatible: MindSpore "
         "requires OpenMPI-4.0.3.\n";
  }
  collective_inited_ = true;
  collective_handle_ = handle;
}

uint32_t CollectiveInitializer::local_rank_id() {
  if (!collective_inited_) {
    MS_LOG(EXCEPTION) << "Collective communication is not initialized yet.";
    return UINT32_MAX;
  }
  uint32_t local_rank_id;
  if (use_mpi_) {
    MS_EXCEPTION_IF_NULL(collective_handle_);
    auto get_local_rank_funcptr =
      reinterpret_cast<GetLocalRankId>(dlsym(const_cast<void *>(collective_handle_), "local_rank_id"));
    MS_EXCEPTION_IF_NULL(get_local_rank_funcptr);
    local_rank_id = IntToUint((*get_local_rank_funcptr)());
  } else {
    local_rank_id = distributed::cluster::ClusterContext::instance()->local_rank_id();
  }

  MS_LOG(INFO) << "The local rank id of this process is " << local_rank_id;
  return local_rank_id;
}

bool CollectiveInitializer::CreateCommGroup(const std::string &group_name, const std::vector<unsigned int> &ranks) {
  if (!collective_inited_) {
    MS_LOG(EXCEPTION) << "Collective communication is not initialized yet.";
    return false;
  }

  if (use_mpi_) {
    MS_EXCEPTION_IF_NULL(collective_handle_);
    auto create_comm_group_funcptr =
      reinterpret_cast<CreateCommGroupFunc>(dlsym(const_cast<void *>(collective_handle_), "CreateCommGroup"));
    MS_EXCEPTION_IF_NULL(create_comm_group_funcptr);
    return (*create_comm_group_funcptr)(group_name, ranks);
  } else {
    return distributed::cluster::ClusterContext::instance()->CreateCommunicationGroup(group_name, ranks);
  }
}

uint32_t CollectiveInitializer::GetRankIDByGroup(const std::string &group_name) {
  if (!collective_inited_) {
    MS_LOG(EXCEPTION) << "Collective communication is not initialized yet.";
    return false;
  }

  if (use_mpi_) {
    MS_EXCEPTION_IF_NULL(collective_handle_);
    auto get_rank_id_funcptr =
      reinterpret_cast<GetRankIDByGroupFunc>(dlsym(const_cast<void *>(collective_handle_), "GetRankIDByGroup"));
    MS_EXCEPTION_IF_NULL(get_rank_id_funcptr);
    return IntToUint((*get_rank_id_funcptr)(group_name));
  } else {
    return distributed::cluster::ClusterContext::instance()->GetRankId(group_name);
  }
}

uint32_t CollectiveInitializer::GetGroupSize(const std::string &group_name) {
  if (!collective_inited_) {
    MS_LOG(EXCEPTION) << "Collective communication is not initialized yet.";
    return false;
  }

  if (use_mpi_) {
    MS_EXCEPTION_IF_NULL(collective_handle_);
    auto get_group_size_funcptr =
      reinterpret_cast<GetGroupSizeFunc>(dlsym(const_cast<void *>(collective_handle_), "GetGroupSize"));
    MS_EXCEPTION_IF_NULL(get_group_size_funcptr);
    return IntToUint((*get_group_size_funcptr)(group_name));
  } else {
    return distributed::cluster::ClusterContext::instance()->GetGroupSize(group_name);
  }
}

bool CollectiveInitializer::DestroyGroup(const std::string &group_name) {
  if (!collective_inited_) {
    MS_LOG(EXCEPTION) << "Collective communication is not initialized yet.";
    return false;
  }

  if (use_mpi_) {
    MS_EXCEPTION_IF_NULL(collective_handle_);
    auto destroy_group_funcptr =
      reinterpret_cast<DestroyGroupFunc>(dlsym(const_cast<void *>(collective_handle_), "DestroyGroup"));
    MS_EXCEPTION_IF_NULL(destroy_group_funcptr);
    return (*destroy_group_funcptr)(group_name);
  } else {
    return distributed::cluster::ClusterContext::instance()->DestroyCommunicationGroup(group_name);
  }
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
