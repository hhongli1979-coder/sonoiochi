/**
 * Copyright 2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_SHARED_MEMORY_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_SHARED_MEMORY_H_

#include <sys/shm.h>
#include <sys/stat.h>
#include <memory>
#include <mutex>
#include <string>
#include "minddata/dataset/engine/cache/cache_ipc.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_common.h"
#include "minddata/dataset/util/arena.h"

namespace mindspore {
namespace dataset {
/// \brief Generate a shared memory key using the tcp/ip port.
/// \note It must be called after the multi device queue server generates the unix socket or ftok will fail.
/// \note Caller must check the return value. -1 means ftok failed.
/// \param[in] port
/// \param[out] err. If not null and ftok fails, this will contain the value of errno
/// \return key
inline key_t PortToMultiDeviceQueueFtok(int port, int *err) {
  key_t shmkey = -1;
  const std::string unix_path = PortToMultiDeviceQueueUnixSocketPath(port);
  shmkey = ftok(unix_path.data(), 'b');
  if (err != nullptr && shmkey == (key_t)-1) {
    *err = errno;
  }
  return shmkey;
}

/// This is a derived class of Arena but resides in shared memory
class MultiDeviceQueueSharedMemory : public MemoryPool {
 public:
  // Disable copy and assignment constructor
  MultiDeviceQueueSharedMemory(const MultiDeviceQueueSharedMemory &) = delete;
  MultiDeviceQueueSharedMemory &operator=(const MultiDeviceQueueSharedMemory &) = delete;
  ~MultiDeviceQueueSharedMemory() override;
  /// \brief Create an Arena in shared memory
  /// \param[out] p_ba Pointer to a unique_ptr
  /// \param shmkey Shared memory key
  /// \param val_in_GB size of shared memory in gigabyte
  /// \return Status object
  static Status CreateArena(std::unique_ptr<MultiDeviceQueueSharedMemory> *out, int32_t port, size_t val_in_GB);

  /// \brief This returns where we attach to the shared memory.
  /// Some gRPC requests will ask for a shared memory block, and
  /// we can't return the absolute address as this makes no sense
  /// in the client. So instead we will return an address relative
  /// to the base address of the shared memory where we attach to.
  /// \return Base address of the shared memory.
  const void *SharedMemoryBaseAddr() const { return shm_.SharedMemoryBaseAddr(); }

  /// As a derived class of MemoryPool, we have to implement the following
  /// But we simply transfer the call to the implementation class
  Status Allocate(size_t size, void **pVoid) override {
    std::unique_lock<std::mutex> lock(mux_);
    return impl_->Allocate(size, pVoid);
  }
  Status Reallocate(void **pVoid, size_t old_sz, size_t new_sz) override {
    std::unique_lock<std::mutex> lock(mux_);
    return impl_->Reallocate(pVoid, old_sz, new_sz);
  }
  void Deallocate(void *pVoid) override {
    std::unique_lock<std::mutex> lock(mux_);
    impl_->Deallocate(pVoid);
  }
  uint64_t get_max_size() const override { return impl_->get_max_size(); }
  int PercentFree() const override {
    std::unique_lock<std::mutex> lock(mux_);
    return impl_->PercentFree();
  }

  /// \brief Dump the memory allocation block.
  friend std::ostream &operator<<(std::ostream &os, const MultiDeviceQueueSharedMemory &s) {
    os << *(s.impl_);
    return os;
  }

 private:
  Status Init();

  mutable std::mutex mux_;
  int32_t val_in_GB_;
  int32_t port_;
  SharedMemory shm_;
  std::unique_ptr<ArenaImpl> impl_;
  /// Private constructor. Not to be called directly.
  MultiDeviceQueueSharedMemory(int32_t port, size_t val_in_GB);
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_SHARED_MEMORY_H_
