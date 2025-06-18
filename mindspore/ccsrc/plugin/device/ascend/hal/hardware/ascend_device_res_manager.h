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
#include "plugin/res_manager/ascend/symbol_interface/hal_symbol.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_hal_manager.h"
#include <sys/shm.h>
#include "acl/acl.h"
#include "common/device_address.h"

namespace mindspore {
namespace device {
namespace ascend {
const int kSwapPermission = 0600;

enum class RmaDevModel {
  SVM_MAP_DEV,  // 910_93
  PCIE_TH_DEV,  // 910B
  ERROR_CHIP_TYPE
};
class AscendSystemAllocator : public AddressAllocator {
 public:
  void *Alloc(size_t size, uint32_t stream_id) override {
    MS_LOG(ERROR) << "AscendSystemAllocator::Alloc!";
    // 0. set device id
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    AscendHalManager::GetInstance().SetContext(device_id);

    // 1. 检查Ascend设备环境
    if (!ms_context || ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice) {
      MS_LOG(ERROR) << "Only support Ascend backend!";
      return nullptr;
    }
    g_rmaDevModel = GetRmDevModel();
    // 3. 根据SOC类型选择内存分配策略
    void *ptr = nullptr;
    if (g_rmaDevModel == RmaDevModel::PCIE_TH_DEV) {
      MS_LOG(ERROR) << "Ascend backend alloc 910B";
      ptr = AllocWithSharedMemory(size);
    } else if (g_rmaDevModel == RmaDevModel::SVM_MAP_DEV) {
      MS_LOG(ERROR) << "Ascend backend alloc 910_93";
      ptr = AllocWithHostMemory(size);
    } else {
      MS_LOG(ERROR) << "Ascend not supported";
      return nullptr;
    }
    // 4. 注册 register 地址
    void *registered_ptr = RegisterMem(ptr, size, device_id);
    if (!registered_ptr) {
      MS_LOG(ERROR) << "Allocation failed for size: " << size;
      return nullptr;
    }
    MS_LOG(ERROR) << "Allocated " << size << " bytes at " << ptr;
    return registered_ptr;
  }

  bool Free(void *ptr) override {
    if (!ptr) return true;
    // 1. 获取type类型确定释放方式
    g_rmaDevModel = GetRmDevModel();
    bool ret = false;

    // 2. unregister memory
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    halHostUnregister(ptr, device_id);

    // 3. free memory
    if (g_rmaDevModel == RmaDevModel::PCIE_TH_DEV) {
      MS_LOG(ERROR) << "Ascend backend Free 910B";
      ret = FreeSharedMemory(ptr, device_id);
    } else if (g_rmaDevModel == RmaDevModel::SVM_MAP_DEV) {
      MS_LOG(ERROR) << "Ascend backend Free 910_93";
      ret = FreeHostMemory(ptr);
    }
    MS_LOG(ERROR) << "Free memory at " << ptr << (ret ? " succeeded" : " failed");
    return ret;
  }

 private:
  uint32_t GetRegisterFlag(RmaDevModel mode) {
    switch (mode) {
      case RmaDevModel::SVM_MAP_DEV:
        return HOST_SVM_MAP_DEV;
      default:
        return HOST_MEM_MAP_DEV_PCIE_TH;
    }
  }
  // 注册内存
  void *RegisterMem(void *memory, uint64_t datalen, int deviceId) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint32_t flag = GetRegisterFlag(g_rmaDevModel);
    void *svmmem = nullptr;
    drvError_t drvRet = DRV_ERROR_NOT_SUPPORT;  // 换一个其他类型
    drvRet = halHostRegister(memory, datalen, flag, deviceId, &svmmem);
    if (drvRet != DRV_ERROR_NONE) {
      if (g_rmaDevModel == RmaDevModel::PCIE_TH_DEV) {
        FreeSharedMemory(memory, deviceId);
      } else {
        FreeHostMemory(memory);
      }
      MS_LOG(ERROR) << "halHostRegister failed, drvRet error code: " << std::to_string(static_cast<int32_t>(drvRet));
    }
    MS_LOG(ERROR) << "halHostRegister succ, drvRet error code: " << std::to_string(static_cast<int32_t>(drvRet));
    return svmmem;
  }

  RmaDevModel GetRmDevModel() {
    // 1. 获取SOC类型确定释放方式
    const char *soc_name_c = CALL_ASCEND_API(aclrtGetSocName);
    std::string soc_name(soc_name_c ? soc_name_c : "unknown");
    MS_LOG(ERROR) << "Ascend backend Free soc_name_c" << soc_name;
    if (soc_name.find("910B") != std::string::npos) {
      return RmaDevModel::PCIE_TH_DEV;
    } else if (soc_name.find("910_93") != std::string::npos) {
      return RmaDevModel::SVM_MAP_DEV;
    } else {
      MS_LOG(ERROR) << "unsupported chip type";
    }
    return RmaDevModel::ERROR_CHIP_TYPE;
  }

  // 共享内存分配（910B） 申请host内存
  void *AllocWithSharedMemory(size_t size) {
    auto key = std::hash<std::string>()("mindspore_shm");
    auto shmId_tmp = shmget(key, size, IPC_CREAT | IPC_EXCL | 0666);
    if (shmId_tmp == -1) {
      MS_LOG(ERROR) << "shmget failed: " << strerror(errno);
      return nullptr;
    }
    void *ptr = shmat(shmId_tmp, nullptr, 0);
    if (ptr == (void *)-1) {
      // 分配失败，释放内存
      shmctl(shmId_tmp, IPC_RMID, nullptr);
      MS_LOG(ERROR) << "shmat failed: " << strerror(errno);
      shmId_tmp = -1;
      return nullptr;
    }
    if (memset_s(ptr, size, 0, size) != EOK) {
      shmctl(shmId_tmp, IPC_RMID, nullptr);
      MS_LOG(ERROR) << "shmat memset failed: ";
    }
    // 记录分配信息以便释放
    std::lock_guard<std::mutex> lock(mutex_);
    shm_map_[ptr] = shmId_tmp;
    MS_LOG(ERROR) << "AllocWithSharedMemory shmget succ: ";
    return ptr;
  }

  // 主机内存分配（910_93）
  void *AllocWithHostMemory(size_t size) {
    void *ptr = nullptr;
    aclError ret = CALL_ASCEND_API(aclrtMallocHost, &ptr, size);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtMallocHost failed: " << ret;
      return nullptr;
    }
    aclError ret_memset = CALL_ASCEND_API(aclrtMemset, &ptr, size, 0, size);
    if (ret_memset != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtMallocHost failed: " << ret;
      FreeHostMemory(ptr);
      return nullptr;
    }
    return ptr;
  }

  // 共享内存释放
  bool FreeSharedMemory(void *ptr, int deviceId) {
    int shmId = -1;
    // 使用封装后的函数获取shmId
    if (!GetAndRemoveShmId(ptr, shmId)) {
      MS_LOG(ERROR) << "GetAndRemoveShmId failed!";
      return false;
    }
    if (shmdt(ptr) == -1) {
      MS_LOG(ERROR) << "shmdt failed: " << strerror(errno);
      return false;
    }
    shmctl(shmId, IPC_RMID, nullptr);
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

  bool GetAndRemoveShmId(void *ptr, int &shmId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shm_map_.find(ptr);
    if (it == shm_map_.end()) {
      MS_LOG(ERROR) << "Unknown shared memory pointer: " << ptr;
      return false;
    }
    shmId = it->second;
    shm_map_.erase(it);
    return true;
  }

 private:
  std::string socName_ = "unknown";
  std::mutex mutex_;
  RmaDevModel g_rmaDevModel = RmaDevModel::ERROR_CHIP_TYPE;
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
