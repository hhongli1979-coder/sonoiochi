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

#include "runtime/device/ascend/distribute/ascend_collective.h"
#include "utils/log_adapter.h"
namespace mindspore {
namespace device {
namespace ascend {
namespace collective {
HcclCollectiveGroup &HcclCollectiveGroup::instance() {
  static HcclCollectiveGroup instance;
  return instance;
}

void HcclCollectiveGroup::FinalizeCollective() {
  MS_LOG(INFO) << "Finalize Collective";
  if (collective_handle_ != nullptr) {
    auto mpi_finalize_funcptr = reinterpret_cast<void (*)()>(dlsym(collective_handle_, "FinalizeMPI"));
    MS_EXCEPTION_IF_NULL(mpi_finalize_funcptr);
    (*mpi_finalize_funcptr)();
    if (dlclose(collective_handle_) != 0) {
      MS_LOG(EXCEPTION) << "Closing libascend_collective.so handle failed.";
    }
  }
}

bool HcclCollectiveGroup::InitCollective() {
  MS_LOG(INFO) << "InitCollective";
  if (inited_) return true;
  void *handle = dlopen("libascend_collective.so", RTLD_LAZY);
  if (handle == nullptr) {
    MS_LOG(EXCEPTION)
      << "Loading libascend_collective.so failed. Many reasons could cause this:\n1.libascend_collective.so is not "
         "installed.\n2.hccl is not "
         "installed or found.\n3.mpi is not installed or found";
  }
  auto mpi_init_funcptr = reinterpret_cast<void (*)()>(dlsym(handle, "InitMPI"));
  MS_EXCEPTION_IF_NULL(mpi_init_funcptr);
  (*mpi_init_funcptr)();
  collective_handle_ = handle;
  inited_ = true;
  MS_LOG(INFO) << "InitCollective success";
  return true;
}
HcclComm HcclCollectiveGroup::GetGroupComm(const std::string &name) {
  if (!inited_) MS_LOG(EXCEPTION) << "HcclCollectiveGroup not inited";
  auto mpi_funcptr = reinterpret_cast<HcclComm (*)(const std::string &)>(dlsym(collective_handle_, "GetGroupComm"));
  MS_EXCEPTION_IF_NULL(mpi_funcptr);
  return (*mpi_funcptr)(name);
}
int HcclCollectiveGroup::GetRankSize(const std::string &name) {
  if (!inited_) MS_LOG(EXCEPTION) << "HcclCollectiveGroup not inited";
  auto mpi_funcptr = reinterpret_cast<int (*)(const std::string &)>(dlsym(collective_handle_, "GetGroupSize"));
  MS_EXCEPTION_IF_NULL(mpi_funcptr);
  return (*mpi_funcptr)(name);
}
int HcclCollectiveGroup::GetRankId(const std::string &name) {
  if (!inited_) MS_LOG(EXCEPTION) << "HcclCollectiveGroup not inited";
  auto mpi_funcptr = reinterpret_cast<int (*)(const std::string &)>(dlsym(collective_handle_, "GetRankIdByGroup"));
  MS_EXCEPTION_IF_NULL(mpi_funcptr);
  return (*mpi_funcptr)(name);
}
int HcclCollectiveGroup::GetDeviceId() {
  if (!inited_) MS_LOG(EXCEPTION) << "HcclCollectiveGroup not inited";
  auto mpi_funcptr = reinterpret_cast<int (*)()>(dlsym(collective_handle_, "GetDeviceId"));
  MS_EXCEPTION_IF_NULL(mpi_funcptr);
  return (*mpi_funcptr)();
}
void HcclCollectiveGroup::CreateCommGroup(const std::string &name, const std::vector<unsigned int> &ranks) {
  if (!inited_) MS_LOG(EXCEPTION) << "HcclCollectiveGroup not inited";
  auto mpi_funcptr = reinterpret_cast<bool (*)(const std::string &, const std::vector<unsigned int> &)>(
    dlsym(collective_handle_, "CreateCommForGroup"));
  MS_EXCEPTION_IF_NULL(mpi_funcptr);
  (*mpi_funcptr)(name, ranks);
}
void HcclCollectiveGroup::DestroyCommGroup() {
  if (!inited_) MS_LOG(EXCEPTION) << "HcclCollectiveGroup not inited";
  auto mpi_funcptr = reinterpret_cast<void (*)()>(dlsym(collective_handle_, "DestroyHcclComm"));
  MS_EXCEPTION_IF_NULL(mpi_funcptr);
  (*mpi_funcptr)();
}
}  // namespace collective
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
