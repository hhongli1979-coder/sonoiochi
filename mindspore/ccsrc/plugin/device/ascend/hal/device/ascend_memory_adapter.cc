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

#include "plugin/device/ascend/hal/device/ascend_memory_adapter.h"

#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <set>
#include "ir/func_graph.h"
#include "runtime/mem.h"
#include "acl/acl_rt.h"
#include "utils/ms_context.h"
#include "utils/convert_utils_base.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"

namespace mindspore {
namespace device {
namespace ascend {

static constexpr const char kGMemLibName[] = "libgmem.so";
static constexpr const char kMsEnableGmem[] = "MS_ENABLE_GMEM";

constexpr uint64_t kAscendMemAlignSize = 512;
constexpr double kMSMemoryRatio = 0.9375;           // 15/16
constexpr double kReservedMemoryRatio = 0.0625;     // 1/16
constexpr size_t kPerHugePageMemorySize = 2097152;  // 2mb
constexpr size_t kExtraReservedMemory = 10485760;   // 10mb
constexpr double kHalfRatio = 0.5;
constexpr uint64_t kOverflowAddrSize = 512;
constexpr char kGlobalOverflowWorkspace[] = "GLOBAL_OVERFLOW_WORKSPACE";
constexpr uint64_t kAscendMmapAlignSize = 1 << 21;

void *callback_thread_func(void *data) {
  pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, nullptr);
  pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, nullptr);
#ifdef WITH_BACKEND
  auto callback_thread = reinterpret_cast<CallbackThread *>(data);
  while (callback_thread->flag_.load()) {
    MS_LOG(DEBUG) << "Enter callback thread loop.";
    aclrtProcessReport(callback_thread->default_timeout_);
  }
  MS_LOG(INFO) << "Exit callback thread loop.";
#endif
  return data;
}

size_t AscendMemAdapter::GetRoundDownAlignSize(size_t input_size) {
  return (input_size / kAscendMemAlignSize) * kAscendMemAlignSize;
}

size_t AscendMemAdapter::GetRoundUpAlignSize(size_t input_size) {
  return ((input_size + kAscendMemAlignSize - 1) / kAscendMemAlignSize) * kAscendMemAlignSize;
}

bool AscendMemAdapter::IsMemoryPoolRecycle() {
  static const char kMemoryPoolRecycle[] = "MS_MEMORY_POOL_RECYCLE";
  static const auto memory_pool_recycle = common::GetEnv(kMemoryPoolRecycle);
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto runtime_num_threads = static_cast<size_t>(context_ptr->get_param<uint32_t>(MS_CTX_RUNTIME_NUM_THREADS));
  return memory_pool_recycle == "1" && runtime_num_threads == 1 && IsEnableRefMode();
}

bool AscendMemAdapter::Initialize() {
  if (initialized_) {
    return true;
  }

  auto [flag, free_eager] = OpenGMemLib();
  is_eager_free_enabled_ = flag;
  free_eager_ = free_eager;

  auto ret = aclrtGetMemInfo(ACL_HBM_MEM, &device_hbm_free_size_, &device_hbm_total_size_);
  if (ret != ACL_ERROR_NONE || device_hbm_total_size_ == 0) {
    MS_LOG(EXCEPTION) << "Internal Error: Get Device HBM memory size failed, ret = " << ret
                      << ", total HBM size :" << device_hbm_total_size_;
  }

  if (device_hbm_free_size_ < LongToSize(DoubleToLong(device_hbm_total_size_ * kHalfRatio))) {
    auto context_ptr = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context_ptr);
    unsigned int device_id = context_ptr->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    MS_LOG(EXCEPTION) << "#umsg#Framework Error Message:#umsg#Malloc device memory failed, free memory size is less "
                         "than half of total memory size."
                      << "Device " << device_id << " Device HBM total size:" << device_hbm_total_size_
                      << " Device HBM free size:" << device_hbm_free_size_
                      << " may be other processes occupying this card, check as: ps -ef|grep python";
  }

  // get user define max backend memory
  auto user_define_ms_size = GetDeviceMemSizeFromContext();
  auto recommend_mem_size_for_others = LongToSize(DoubleToLong(device_hbm_free_size_ * kReservedMemoryRatio));
  size_t reserved_mem_size_for_others;
  if (user_define_ms_size == 0) {
    ms_used_hbm_size_ = DoubleToLong(device_hbm_free_size_ * kMSMemoryRatio);
    // sub the extra reserved 10mb after rounding down the 2mb
    ms_used_hbm_size_ = (ms_used_hbm_size_ / kPerHugePageMemorySize) * kPerHugePageMemorySize - kExtraReservedMemory;
    reserved_mem_size_for_others = device_hbm_free_size_ - SizeToLong(ms_used_hbm_size_);
  } else {
    if (user_define_ms_size >= device_hbm_free_size_) {
      MS_LOG(EXCEPTION)
        << "#umsg#Framework Error Message:#umsg#The Free Device Memory Size is "
        << (SizeToFloat(device_hbm_free_size_) / kGBToByte)
        << " GB, variable_memory_max_size/max_device_memory should be in range (0-"
        << (SizeToFloat(device_hbm_free_size_) / kMBToByte) << "]MB, but got "
        << (SizeToFloat(user_define_ms_size) / kMBToByte)
        << "MB, please set the context key 'variable_memory_max_size'/'max_device_memory' in valid range.";
    }
    ms_used_hbm_size_ = SizeToLong(user_define_ms_size);

    reserved_mem_size_for_others = device_hbm_total_size_ - LongToSize(ms_used_hbm_size_);
    if (reserved_mem_size_for_others < recommend_mem_size_for_others) {
      MS_LOG(WARNING) << "Reserved memory size for other components(" << reserved_mem_size_for_others
                      << ") is less than recommend size(" << recommend_mem_size_for_others
                      << "), It may lead to Out Of Memory in HCCL or other components, Please double check context key "
                         "'variable_memory_max_size'/'max_device_memory'";
    }
  }

  if (is_eager_free_enabled_) {
    ms_used_hbm_size_ = SizeToLong(GetRoundDownAlignSizeByEagerFree(ms_used_hbm_size_));
  } else {
    ms_used_hbm_size_ = SizeToLong(GetRoundDownAlignSize(ms_used_hbm_size_));
  }
  max_available_ms_hbm_size_ = ms_used_hbm_size_;
  MS_LOG(INFO) << "Device HBM Size:" << device_hbm_total_size_ / kMBToByte
               << "M, Device free HBM Size:" << device_hbm_free_size_ / kMBToByte
               << "M, Reserved HBM size for Other Components(HCCL/rts/etc.):"
               << reserved_mem_size_for_others / kMBToByte
               << "M, Recommend Reserved HBM size for Other Components:" << recommend_mem_size_for_others / kMBToByte
               << "M, User define MindSpore HBM Size:" << user_define_ms_size / kGBToByte
               << "G, MindSpore Used HBM Size:" << ms_used_hbm_size_ / kMBToByte << "M.";

  device_mem_base_addr_ = MallocFromRts(ms_used_hbm_size_);
  static_mem_offset_ = ms_used_hbm_size_;
  cur_dynamic_mem_offset_ = 0;
  max_dynamic_mem_offset_ = 0;
  history_max_dynamic_mem_offset_ = 0;
  MS_LOG(INFO) << "Ascend Memory Adapter initialize success, Memory Statistics:" << DevMemStatistics();
  initialized_ = true;
  return true;
}

bool AscendMemAdapter::DeInitialize() {
  if (!initialized_) {
    MS_LOG(INFO) << "DeInitialize Ascend Memory Adapter when it is not initialize";
    return false;
  }

  auto ret = FreeToRts(device_mem_base_addr_, ms_used_hbm_size_);
  if (ret) {
    MS_LOG(INFO) << " Ascend Memory Adapter deinitialize success, statistics:" << DevMemStatistics();
    if (common::IsNeedProfileMemory() || common::IsNeedMemoryStatistic()) {
      MS_LOG(WARNING) << " Ascend Memory Adapter deinitialize success, statistics:" << DevMemStatistics();
    }
    device_hbm_total_size_ = 0;
    device_hbm_free_size_ = 0;
    max_available_ms_hbm_size_ = 0;
    device_mem_base_addr_ = nullptr;
    ms_used_hbm_size_ = 0;

    cur_dynamic_mem_offset_ = 0;
    max_dynamic_mem_offset_ = 0;
    history_max_dynamic_mem_offset_ = 0;
    dynamic_memory_block_list_.clear();

    static_mem_offset_ = 0;
    static_memory_block_list_.clear();

    if (is_eager_free_enabled_) {
      CloseGMemLib();

#ifdef WITH_BACKEND
      for (auto iter = callback_map_.begin(); iter != callback_map_.end();) {
        rtStream_t stream = iter->first;
        iter++;
        RemoveCallbackThread(stream);
      }
#endif
    }

    initialized_ = false;
  }

  return ret;
}

uint8_t *AscendMemAdapter::MallocStaticDevMem(size_t size, const std::string &tag) {
  std::lock_guard<std::mutex> locker(mutex_);
  size = GetRoundUpAlignSize(size);
  if (!common::IsNeedProfileMemory() && (static_mem_offset_ < static_cast<int64_t>(size) ||
                                         (static_mem_offset_ - static_cast<int64_t>(size)) < max_dynamic_mem_offset_)) {
    MS_LOG(INFO) << DevMemDetailInfo();
    MS_LOG(EXCEPTION) << "#umsg#Framework Error Message:#umsg#Out of Memory!!! Request memory size: " << size
                      << "B, Memory Statistic:" << DevMemStatistics()
                      << "\nPlease try to reduce 'batch_size' or check whether exists extra large shape. For more "
                         "details, please refer to 'Out of Memory' at https://www.mindspore.cn .";
  }
  int64_t new_static_offset = static_mem_offset_ - static_cast<int64_t>(size);
  auto memory_block_ptr = device_mem_base_addr_ + new_static_offset;
  static_mem_offset_ = new_static_offset;
  static_memory_block_list_.push_back(std::make_shared<MemoryBlock>(memory_block_ptr, size, tag));
  return memory_block_ptr;
}

uint8_t *AscendMemAdapter::MallocDynamicDevMem(size_t size, const std::string &tag) {
  std::lock_guard<std::mutex> locker(mutex_);
  size = GetRoundUpAlignSize(size);
  int64_t new_dynamic_offset = cur_dynamic_mem_offset_ + static_cast<int64_t>(size);
  if (!common::IsNeedProfileMemory() && new_dynamic_offset > static_mem_offset_) {
    MS_LOG(INFO) << DevMemDetailInfo();
    MS_LOG(EXCEPTION) << "#umsg#Framework Error Message:#umsg#Out of Memory!!! Request memory size: " << size
                      << "B, Memory Statistic:" << DevMemStatistics()
                      << "\nPlease try to reduce 'batch_size' or check whether exists extra large shape. For more "
                         "details, please refer to 'Out of Memory' at https://www.mindspore.cn .";
  }

  auto memory_block_ptr = device_mem_base_addr_ + cur_dynamic_mem_offset_;
  cur_dynamic_mem_offset_ = new_dynamic_offset;
  max_dynamic_mem_offset_ = std::max(cur_dynamic_mem_offset_, max_dynamic_mem_offset_);
  history_max_dynamic_mem_offset_ = std::max(max_dynamic_mem_offset_, history_max_dynamic_mem_offset_);
  dynamic_memory_block_list_.push_back(std::make_shared<MemoryBlock>(memory_block_ptr, size, tag));

  return memory_block_ptr;
}

uint8_t *AscendMemAdapter::GetBaseAddr() const { return device_mem_base_addr_; }

void AscendMemAdapter::ResetDynamicMemory() {
  cur_dynamic_mem_offset_ = 0;
  if (IsMemoryPoolRecycle()) {
    max_dynamic_mem_offset_ = 0;
  }
  if (is_eager_free_enabled_) {
    FreeDeviceMemByEagerFree(device_mem_base_addr_, ms_used_hbm_size_);
  }
}

std::string AscendMemAdapter::DevMemStatistics() const {
  std::ostringstream oss;
  oss << "\nDevice HBM memory size: " << device_hbm_total_size_ / kMBToByte << "M";
  oss << "\nMindSpore Used memory size: " << ms_used_hbm_size_ / kMBToByte << "M";
  oss << "\nMindSpore memory base address: " << reinterpret_cast<void *>(device_mem_base_addr_);
  oss << "\nTotal Static Memory size: " << (ms_used_hbm_size_ - static_mem_offset_) / kMBToByte << "M";
  oss << "\nTotal Dynamic memory size: " << history_max_dynamic_mem_offset_ / kMBToByte << "M";
  if (IsMemoryPoolRecycle()) {
    oss << "\nActual peak memory usage: " << actual_peak_memory_ / kMBToByte << "M";
  }
  oss << "\nDynamic memory size of this graph: " << cur_dynamic_mem_offset_ / kMBToByte << "M";
  oss << std::endl;
  return oss.str();
}

std::string AscendMemAdapter::DevMemDetailInfo() const {
  std::ostringstream oss;
  oss << "\nMemory Detail Info:";
  oss << "\nStatic Memory Blocks:";
  oss << "\nAddress \t Size \t tag \t";
  for (const auto &blk : static_memory_block_list_) {
    oss << "\n" << blk->mem_ptr << "\t" << blk->mem_size << "\t" << blk->mem_tag;
  }

  oss << "\nDynamic Memory Blocks:";
  oss << "\nAddress \t Size \t tag \t";
  for (const auto &blk : dynamic_memory_block_list_) {
    oss << "\n" << blk->mem_ptr << "\t" << blk->mem_size << "\t" << blk->mem_tag;
  }
  return oss.str();
}

size_t AscendMemAdapter::GetDeviceMemSizeFromContext() const {
  static const std::set<std::string> kAscend910BVersions = {"Ascend910B1", "Ascend910B2", "Ascend910B3", "Ascend910B4"};
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  size_t size_from_context;
  auto max_device_memory = context->get_param<float>(MS_CTX_MAX_DEVICE_MEMORY);
  auto soc_version = device::ascend::GetSocVersion();
  const float kAscendMaxDeviceMemory =
    kAscend910BVersions.find(soc_version) != kAscend910BVersions.end() ? 64.0f : 32.0f;
  if (max_device_memory <= kAscendMaxDeviceMemory) {
    MS_LOG(INFO) << "context max_device_memory:" << max_device_memory;
    size_from_context = FloatToSize(max_device_memory * kGBToByte);
  } else {
    auto variable_memory_max_size = context->get_param<std::string>(MS_CTX_VARIABLE_MEMORY_MAX_SIZE);
    if (variable_memory_max_size == "0") {
      return 0;
    }
    MS_LOG(INFO) << "context variable_memory_max_size:" << variable_memory_max_size;
    auto pos = variable_memory_max_size.find('*');
    if (pos == std::string::npos) {
      MS_LOG(EXCEPTION) << "Invalid variable_memory_max_size";
    }
    auto gb_str = variable_memory_max_size.substr(0, pos);
    auto gb_var = std::stoull(gb_str);
    MS_LOG(INFO) << "variable_memory_max_size(GB):" << gb_var;
    size_from_context = gb_var * kGBToByte;
  }

  return size_from_context;
}

const size_t AscendMemAdapter::GetRoundUpAlignSizeByEagerFree(size_t input_size) const {
  return (input_size + kAscendMmapAlignSize - 1) & ~(kAscendMmapAlignSize - 1);
}

const size_t AscendMemAdapter::GetRoundDownAlignSizeByEagerFree(size_t input_size) const {
  return input_size & ~(kAscendMmapAlignSize - 1);
}

size_t AscendMemAdapter::AllocDeviceMemByEagerFree(size_t size, DeviceMemPtr *addr) const {
  size_t align_size = GetRoundUpAlignSizeByEagerFree(size);
  uint8_t *alloc_addr = MmapMemory(align_size, nullptr);
  if (alloc_addr == nullptr) {
    MS_LOG(WARNING) << "Malloc memory failed.";
    return 0;
  }
  *addr = alloc_addr;
  return align_size;
}

size_t AscendMemAdapter::FreeDeviceMemByEagerFree(const DeviceMemPtr addr, const size_t size) const {
  MS_LOG(INFO) << "Enter ascend eager free device mem, addr : " << addr << ", size : " << size << ".";
  if (size <= 0) {
    MS_LOG(WARNING) << "Size is non positive.";
    return 0;
  }
  size_t addr_size_t = reinterpret_cast<size_t>(addr);
  // Adjust addr -> round up addr, size -> round down size.
  size_t from_addr = GetRoundUpAlignSizeByEagerFree(addr_size_t);
  size_t end_addr = GetRoundDownAlignSizeByEagerFree(addr_size_t + size);
  if (end_addr <= from_addr) {
    MS_LOG(WARNING) << "End addr : " << end_addr << " is not bigger than from_addr : " << from_addr << ".";
    return 0;
  }
  size_t real_size = end_addr - from_addr;
  MS_LOG(INFO) << "Start to eager free, real_size : " << real_size << ".";
  int ret = free_eager_(from_addr, real_size, nullptr);
  MS_LOG(INFO) << "Eager free return : " << ret << ".";
  if (ret != 0) {
    return 0;
  }
  return real_size;
}

bool AscendMemAdapter::AddCallbackThread(rtStream_t stream) {
  MS_LOG(INFO) << "Enter add callback thread, stream : " << stream << ".";
  if (!is_eager_free_enabled()) {
    return false;
  }
#ifdef WITH_BACKEND
  if (callback_map_.count(stream) > 0) {
    MS_LOG(WARNING) << "Add callback thread failed, stream : " << stream << " is already added.";
    return false;
  }

  auto callback_thread = std::make_shared<CallbackThread>();
  callback_thread->create();
  auto ret = aclrtSubscribeReport(callback_thread->thread_, (aclrtStream)stream);
  if (!ret) {
    MS_LOG(INFO) << "Add callback thread success, stream : " << stream << ".";
    (void)callback_map_.emplace(stream, callback_thread);
    return true;
  } else {
    MS_LOG(ERROR) << "Add callback thread failed, stream : " << stream << ", ret : " << ret;
  }
#endif
  return false;
}

bool AscendMemAdapter::RemoveCallbackThread(rtStream_t stream) {
  MS_LOG(INFO) << "Enter remove callback thread, stream : " << stream << ".";
  if (!is_eager_free_enabled()) {
    return false;
  }
#ifdef WITH_BACKEND
  if (callback_map_.count(stream) == 0) {
    MS_LOG(WARNING) << "Remove callback thread failed, stream : " << stream << " is not exist.";
    return false;
  }
  auto callback_thread = callback_map_.at(stream);
  aclrtUnSubscribeReport(callback_thread->thread_, (aclrtStream)stream);
  callback_thread->cancel();
  callback_map_.erase(stream);
#endif
  return true;
}

std::tuple<bool, LIB_FUNC(GMEM_FREE_EAGER)> AscendMemAdapter::OpenGMemLib() {
  if (common::GetEnv(kMsEnableGmem) != "1") {
    return std::make_tuple(false, nullptr);
  }
  MS_LOG(INFO) << "MS_ENABLE_GMEM is set, try to open gmem.";
  gmem_handle_ = dlopen(kGMemLibName, RTLD_NOW);
  if (gmem_handle_ != nullptr) {
    MS_LOG(WARNING) << "Open GMem lib success, mindspore will use gmem to optimize memory usage.";
    LIB_FUNC(GMEM_FREE_EAGER) gmem_free_eager = DlsymFuncObj(gmemFreeEager, gmem_handle_);
    if (gmem_free_eager != nullptr) {
      return std::make_tuple(true, gmem_free_eager);
    } else {
      MS_LOG(WARNING) << "Load gmem free eager failed.";
      if (dlclose(gmem_handle_) != 0) {
        MS_LOG(ERROR) << "Close GMem lib failed, detail : " << dlerror() << ".";
      }
    }
  }
  MS_LOG(INFO) << "Open GMem lib failed.";
  return std::make_tuple(false, nullptr);
}

void AscendMemAdapter::CloseGMemLib() {
  if (gmem_handle_ != nullptr) {
    MS_LOG(INFO) << "Close GMem lib.";
    if (dlclose(gmem_handle_) != 0) {
      MS_LOG(ERROR) << "Close GMem lib failed, detail : " << dlerror() << ".";
    }
    gmem_handle_ = nullptr;
  } else {
    MS_LOG(WARNING) << "GMem handle is nullptr : " << gmem_handle_ << ".";
  }
}

uint8_t *AscendMemAdapter::MmapMemory(size_t size, void *addr) const {
  MS_LOG(INFO) << "Enter mmap memory, size : " << size << ".";
  if (size <= 0) {
    MS_LOG(ERROR) << "Size : " << size << " is non positive.";
    return nullptr;
  }

#define MAP_PEER_SHARED 0x8000000
  int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_PEER_SHARED;
  int prot = PROT_READ | PROT_WRITE;
  void *mapped_addr = mmap(addr, size, prot, flags, -1, 0);
  if (mapped_addr == MAP_FAILED) {
    MS_LOG(EXCEPTION) << "Mmap failed.";
  }
  MS_LOG(INFO) << "Exit mmap memory, addr : " << mapped_addr << ".";
  return static_cast<uint8_t *>(mapped_addr);
}

bool AscendMemAdapter::MunmapMemory(void *addr, const size_t size) const {
  MS_LOG(INFO) << "Enter munmap memory, addr : " << addr << ", size : " << size << ".";
  auto ret = munmap(addr, size);
  MS_LOG(INFO) << "Exit munmap memory, ret : " << ret << ".";
  return ret != -1;
}

uint8_t *AscendMemAdapter::MallocFromRts(size_t size) const {
  uint8_t *ptr = nullptr;
  if (is_eager_free_enabled_) {
    return MmapMemory(size, reinterpret_cast<void *>(ptr));
  }

  auto ret = rtMalloc(reinterpret_cast<void **>(&ptr), size, RT_MEMORY_HBM, 0);
  if (ret != ACL_RT_SUCCESS) {
    if (ret == ACL_ERROR_RT_MEMORY_ALLOCATION) {
      auto context_ptr = MsContext::GetInstance();
      MS_EXCEPTION_IF_NULL(context_ptr);
      unsigned int device_id = context_ptr->get_param<uint32_t>(MS_CTX_DEVICE_ID);
      size_t free = 0;
      size_t total = 0;
      (void)aclrtGetMemInfo(ACL_HBM_MEM, &free, &total);
      MS_LOG(EXCEPTION) << "#umsg#Framework Error Message:#umsg#Malloc device memory failed, size[" << size << "], ret["
                        << ret << "], "
                        << "Device " << device_id << " Available HBM size:" << total << " free size:" << free
                        << " may be other processes occupying this card, check as: ps -ef|grep python";
    } else {
      MS_EXCEPTION(DeviceProcessError) << "rtMalloc mem size[" << size << "] fail, ret[" << ret << "]";
    }
  } else {
    MS_LOG(INFO) << "Call rtMalloc to allocate device memory Success, size: " << size
                 << " bytes, address start: " << reinterpret_cast<void *>(ptr)
                 << " end: " << reinterpret_cast<void *>(ptr + size);
  }
  return ptr;
}

bool AscendMemAdapter::FreeToRts(void *devPtr, const size_t size) const {
  if (devPtr != nullptr) {
    if (is_eager_free_enabled_) {
      return MunmapMemory(devPtr, size);
    }
    auto ret = aclrtFree(devPtr);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(ERROR) << "aclrtFree mem [" << devPtr << "] fail, ret[" << ret << "]";
      return false;
    }
  }
  return true;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
