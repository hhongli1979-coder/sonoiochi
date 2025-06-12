/**
 * Copyright 2023-2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_RUNTIME_HARDWARE_ASCEND_GE_DEVICE_RES_MANAGER_H_
#define MINDSPORE_CCSRC_RUNTIME_HARDWARE_ASCEND_GE_DEVICE_RES_MANAGER_H_

#include <vector>
#include <memory>
#include <string>
#include <map>
#include <unordered_map>
#include <utility>
#include "ir/tensor.h"
#include "utils/ms_context.h"
#include "plugin/device/ascend/hal/device/ascend_kernel_runtime.h"
#include "plugin/res_manager/ascend/ascend_res_manager.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_base_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include <sys/shm.h>
#include "acl/acl.h"
#include "common/device_address.h"

namespace mindspore {
namespace device {
namespace ascend {
const int kSwapPermission = 0600;

class AscendSystemAllocator : public AddressAllocator {
 public:
  void *Alloc(size_t size, uint32_t stream_id) override {
    MS_LOG(ERROR) << "Ascend backend Alloc";
    // 1. 检查Ascend设备环境
    auto ms_context = MsContext::GetInstance();
    if (!ms_context || ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice) {
      MS_LOG(ERROR) << "Only support Ascend backend!";
      return nullptr;
    }

    // 2. 获取SOC类型
    const char *soc_name_c = CALL_ASCEND_API(aclrtGetSocName);
    if (!soc_name_c) {
      MS_LOG(ERROR) << "Get SOC name failed";
      return nullptr;
    }
    std::string soc_name(soc_name_c);
    MS_LOG(ERROR) << "Ascend backend soc_name_c" << soc_name;

    // 3. 根据SOC类型选择内存分配策略
    void *ptr = nullptr;
    if (soc_name.find("910B") != std::string::npos) {
      MS_LOG(ERROR) << "Ascend backend alloc 910B";
      ptr = AllocWithSharedMemory(size);
    } else if (soc_name.find("910_93") != std::string::npos) {
      MS_LOG(ERROR) << "Ascend backend alloc 910_93";
      ptr = AllocWithDeviceMemory(size);
    } else {
      MS_LOG(ERROR) << "Ascend not supported";
      return nullptr;
    }

    if (ptr) {
      MS_LOG(INFO) << "Allocated " << size << " bytes at " << ptr << " on SOC: " << soc_name;
    } else {
      MS_LOG(ERROR) << "Allocation failed for size: " << size;
    }
    return ptr;
  }

  bool Free(void *ptr) override {
    if (!ptr) return true;

    // 1. 获取SOC类型确定释放方式
    const char *soc_name_c = CALL_ASCEND_API(aclrtGetSocName);
    std::string soc_name(soc_name_c ? soc_name_c : "unknown");
    bool ret = false;
    MS_LOG(ERROR) << "Ascend backend Free soc_name_c" << soc_name;
    if (soc_name.find("910B") != std::string::npos) {
      MS_LOG(ERROR) << "Ascend backend Free 910B" << soc_name;
      ret = FreeSharedMemory(ptr);
    } else if (soc_name.find("910_93") != std::string::npos) {
      MS_LOG(ERROR) << "Ascend backend Free 910_93" << soc_name;
      ret = FreeHostMemory(ptr);
    }
    MS_LOG(ERROR) << "Free memory at " << ptr << " on SOC: " << soc_name << (ret ? " succeeded" : " failed");
    return ret;
  }

 private:
  // 共享内存分配（910B） 申请host内存
  void *AllocWithSharedMemory(size_t size) {
    auto key = std::hash<std::string>()("mindspore_shm");
    int shm_id = shmget(key, size, IPC_CREAT | IPC_EXCL | 0666);
    if (shm_id == -1) {
      MS_LOG(ERROR) << "shmget failed: " << strerror(errno);
      return nullptr;
    }

    void *ptr = shmat(shm_id, nullptr, 0);
    if (ptr == (void *)-1) {
      // 分配失败，释放内存
      shmctl(shm_id, IPC_RMID, nullptr);
      MS_LOG(ERROR) << "shmat failed: " << strerror(errno);
      return nullptr;
    }

    // 记录分配信息以便释放
    std::lock_guard<std::mutex> lock(mutex_);
    shm_map_[ptr] = shm_id;
    return ptr;
  }

  // 主机内存分配（910_93）
  void *AllocWithDeviceMemory(size_t size) {
    void *ptr = nullptr;
    aclError ret = CALL_ASCEND_API(aclrtMallocHost, &ptr, size);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtMallocHost failed: " << ret;
      return nullptr;
    }
    return ptr;
  }

  // 共享内存释放
  bool FreeSharedMemory(void *ptr) {
    int shm_id = -1;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = shm_map_.find(ptr);
      if (it == shm_map_.end()) {
        MS_LOG(ERROR) << "Unknown shared memory pointer";
        return false;
      }
      shm_id = it->second;
      shm_map_.erase(it);
    }

    if (shmdt(ptr) == -1) {
      MS_LOG(ERROR) << "shmdt failed: " << strerror(errno);
      return false;
    }
    shmctl(shm_id, IPC_RMID, nullptr);
    return true;
  }

  // 主机内存释放
  bool FreeHostMemory(void *ptr) {
    aclError ret = CALL_ASCEND_API(aclrtFreeHost, ptr);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtFreeHost failed: " << ret;
      return false;
    }
    return true;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<void *, int> shm_map_;  // ptr -> shm_id
};

std::string GetCurrentDir();
class AscendDeviceResManager : public DeviceResManager {
 public:
  AscendDeviceResManager() {}
  ~AscendDeviceResManager() override = default;

  void Initialize() override;

  void Destroy() override;

  void SetDeterministic() override;

  void SetAclDeterministic() override;

  std::vector<void *> AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                               uint32_t stream_id = kDefaultStreamIndex) const override;

  DeviceAddressPtr CreateDeviceAddress() const override;
  DeviceAddressPtr CreateDeviceAddress(void *ptr, size_t size, const ShapeVector &shape_vector, const Format &format,
                                       TypeId type_id, const std::string &device_name, uint32_t device_id,
                                       uint32_t stream_id, const UserDataPtr &user_data = nullptr) const override;

  bool LoadCollectiveCommLib() override;
  CollectiveCommunicationLib *collective_comm_lib() const override;
  std::shared_ptr<MemoryManager> mem_manager() const override;
  std::shared_ptr<SwapManager> swap_manager() const override;
  bool DestroyEvent(const DeviceEventPtr &event) override;
  bool DestroyAllEvents() override;

  bool IsEnableVmm() const override;

  void ResetStreamAndCtx() override;
  bool BindDeviceToCurrentThread(bool force_bind) const override;
  void *GetStream() const { return ascend_res_manager_->GetStream(); }
  void *GetCopyDataStream() const;
  bool Copy(void *dst, const void *src, uint64_t size, CopyType kind, size_t stream_id) const override;
  SharedCopyResType SharedCopy(void *dst, const void *src, uint64_t size, size_t stream_id) const override;

  // Relevant function to allocate and free device memory of raw ptr.
  bool AllocateMemory(DeviceAddress *const &address, uint32_t stream_id = UINT32_MAX) const override;
  void *AllocateStaticMemory(size_t size, uint32_t stream_id = kDefaultStreamIndex) const;
  void *AllocateMemory(size_t size, uint32_t stream_id = kDefaultStreamIndex) const override;
  void FreeMemory(DeviceAddress *const &address) const override;
  void FreeMemory(void *ptr) const override;
  void FreePartMemorys(const std::vector<void *> &free_addrs, const std::vector<void *> &keep_addrs,
                       const std::vector<size_t> &keep_addr_sizes) const override;
  void DefragMemory() override;

  size_t EmptyCache() override;

  size_t GetMaxUsedMemorySize() const override;

  // Relevant function to manage memory statistics
  size_t GetTotalMemStatistics() const override;
  size_t GetTotalUsedMemStatistics() const override;
  size_t GetTotalIdleMemStatistics() const override;
  size_t GetTotalEagerFreeMemStatistics() const override;
  size_t GetUsedMemPeakStatistics() const override;
  size_t GetReservedMemPeakStatistics() const override;
  std::unordered_map<std::string, std::size_t> GetBlockCountsStatistics() const override;
  std::unordered_map<std::string, std::size_t> GetBlockUnitSizeStatistics() const override;
  std::unordered_map<device::DeviceMemPtr, std::unordered_map<std::string, size_t>> GetCommonMemBlocksInfoStatistics()
    const override;
  std::unordered_map<device::DeviceMemPtr, std::unordered_map<std::string, size_t>>
  GetPersistentMemBlocksInfoStatistics() const override;
  void ResetMaxMemoryReserved() override;
  void ResetMaxMemoryAllocated() override;

  void SwapIn(const void *host_ptr, void *device_ptr, size_t mem_size, void *stream) override;
  void SwapOut(const void *device_ptr, void *host_ptr, size_t mem_size, void *stream) override;

  bool CreateStream(size_t *stream_id) const override;
  bool CreateStreamWithPriority(size_t *stream_id, int32_t priority) const override;
  bool DestroyStream(size_t stream_id) const override;
  size_t QueryStreamSize() const override;
  std::vector<uint32_t> GetStreamIds() const override;
  void *GetStream(size_t stream_id) const override;
  size_t GetCommunicationStreamID() const override;
  size_t GetCommunicationStreamIDByGroup(const std::string &group) const override;
  void SetCurrentStreamId(size_t stream_id) override;
  size_t GetCurrentStreamId() const override;
  bool QueryStream(size_t stream_id) const override;
  bool SyncStream(size_t stream_id = 0) const override;
  bool SyncAllStreams() const override;
  bool SyncNotDefaultStreams() const override;
  size_t DefaultStream() const override;
  std::pair<std::vector<size_t>, std::vector<size_t>> AllocDeviceMemoryForTensorList(
    const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) override;
  tensor::TensorPtr GetSliceByTensorListIndexHandle(const std::vector<tensor::TensorPtr> &tensor_list,
                                                    const std::vector<size_t> &before_padding_size,
                                                    const std::vector<size_t> &after_padding_size, size_t start,
                                                    size_t end) override;
  TensorPtr GetSliceByPaddingShapeHandle(const tensor::TensorPtr &first_tensor, size_t start, size_t end) override;

  int StressDetect() const override;

  int SendRecv(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank) const override;
  int ResetParams(const std::vector<tensor::TensorPtr> &params) const override;
  int CleanTdtChannel() const override;

  DeviceEventPtr CreateRuntimeEvent(bool enable_blocking, bool enable_record_wait);
  DeviceEventPtr CreateEventWithFlag(bool enable_timing, bool blocking, bool use_extensional_api) override;

  bool single_op_multi_stream_enable() const override;
  void set_single_op_multi_stream_enable(bool single_op_multi_stream_enable) override;

  bool GetMemUceInfo(int32_t device_id) override;
  std::vector<uint64_t> GetOptimizerTimestamps() override;
  void UceMemRepair(int32_t device_id) override;
  void StopDevice(int32_t device_id) override;
  std::vector<std::pair<device::DeviceMemPtr, size_t>> GetMemUceAddr() override;
  std::shared_ptr<AddressAllocator> GetSystemAllocator() const override { return system_allocator_; }

 private:
  bool AllocateForHete(DeviceAddress *const &address, HeterogeneousInfoPtr hete_info) const;
  void FreeForHete(HeterogeneousInfoPtr hete_info) const;

  KernelRuntime *runtime_instance_ = nullptr;
  AscendResManager *ascend_res_manager_ = nullptr;
  std::shared_ptr<AscendSystemAllocator> system_allocator_{nullptr};
  bool initialized_ = false;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_HARDWARE_ASCEND_GE_DEVICE_RES_MANAGER_H_
