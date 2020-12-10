#include "backend/kernel_compiler/rdma/rdma_kernel.h"
#include <dlfcn.h>
#include <vector>
#include "common/opskernel/ge_task_info.h"
#include "runtime/device/kernel_runtime.h"
namespace {
// Find so in RPATH or LD_LIBRARY_PATH (/usr/local/Ascend/fwkacllib/lib64/)
constexpr auto kHcomGraphAdaptorPath = "libhcom_graph_adaptor.so";
constexpr auto kHcclPath = "libhccl.so";
}  // namespace
namespace mindspore {
namespace kernel {
void RdmaKernelFactory::Registe(const std::string &name, RdmaKernelCreater &&fun) {
  RdmaKernelMap_.emplace(name, std::move(fun));
}

std::shared_ptr<RdmaKernel> RdmaKernelFactory::Get(const std::string &name) {
  const auto &map = Get().RdmaKernelMap_;
  auto it = map.find(name);
  if (it != map.end() && it->second) {
    return (it->second)();
  }
  return nullptr;
}

RdmaKernelFactory &RdmaKernelFactory::Get() {
  static RdmaKernelFactory _this;
  return _this;
}

const std::vector<size_t> &RdmaKernel::GetInputSizeList() const { return input_size_list_; }
const std::vector<size_t> &RdmaKernel::GetOutputSizeList() const { return output_size_list_; }
const std::vector<size_t> &RdmaKernel::GetWorkspaceSizeList() const { return workspace_size_list_; }

bool RdmaKernel::Init(const AnfNodePtr &anf_node){
  MS_EXCEPTION_IF_NULL(anf_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(anf_node);
  size_t output_num = AnfAlgo::GetOutputTensorNum(anf_node);
  for (size_t i = 0; i < input_num; i++) {
    std::vector<size_t> shape_i = AnfAlgo::GetInputDeviceShape(anf_node, i);
    TypePtr type_ptr = TypeIdToType(AnfAlgo::GetInputDeviceDataType(anf_node, i));
    MS_EXCEPTION_IF_NULL(type_ptr);
    int64_t size_i = 1;
    for (size_t j = 0; j < shape_i.size(); j++) {
      size_i = LongMulWithOverflowCheck(size_i, static_cast<int>(shape_i[j]));
    }
    size_t type_byte = GetTypeByte(type_ptr);
    if (type_byte == 0) {
      return false;
    }
    size_i = LongMulWithOverflowCheck(size_i, SizeToInt(type_byte));
    input_size_list_.push_back(LongToSize(size_i));
  }

  for (size_t i = 0; i < output_num; i++) {
    std::vector<size_t> shape_i = AnfAlgo::GetOutputDeviceShape(anf_node, i);
    TypePtr type_ptr = TypeIdToType(AnfAlgo::GetOutputDeviceDataType(anf_node, i));
    MS_EXCEPTION_IF_NULL(type_ptr);
    int64_t size_i = 1;
    for (size_t j = 0; j < shape_i.size(); j++) {
      size_i = LongMulWithOverflowCheck(size_i, static_cast<int>(shape_i[j]));
    }
    size_t type_byte = GetTypeByte(type_ptr);
    if (type_byte == 0) {
      return false;
    }
    size_i = LongMulWithOverflowCheck(size_i, SizeToInt(type_byte));
    output_size_list_.push_back(LongToSize(size_i));
  }
  return true;
}

bool RdmaKernel::RemoteMemRegister(MemRegisterAddr (&MemRegAddr)[4], int size) {
  auto handle = dlopen(kHcclPath, RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) {
    MS_LOG(ERROR) << "dlopen failed, path:" << kHcclPath;
    return false;
  }
  auto hcom_remote_mem_register =
    (HcclResult(*)(const MemRegisterAddr *, uint32_t))dlsym(handle, "hcom_remote_access_mem_register");
  if (hcom_remote_mem_register == nullptr) {
    MS_LOG(ERROR) << "Failed to get hcom_remote_mem_register function.";
    if (dlclose(handle) != 0) {
      MS_LOG(WARNING) << "Failed to close hcom handle";
    }
    MS_LOG(EXCEPTION) << "Rdma kernel execute failed";
    return false;
  }
  HcclResult hccl_ret = hcom_remote_mem_register(MemRegAddr, size);
  if (hccl_ret != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call hcom_remote_access_mem_register failed";
    return false;
  }
  return true;
}

bool RdmaKernel::HostAllocate(SharedMemInfo &mem_info) {
  rtMallocHostSharedMemoryIn input_para = {mem_info.shm_name.c_str(), static_cast<uint32_t>(mem_info.mem_size), 0};
  rtMallocHostSharedMemoryOut output_para;
  rtError_t rt_ret = rtMallocHostSharedMemory(&input_para, &output_para);
  if (rt_ret != RT_ERROR_NONE || output_para.fd < 0) {
    MS_LOG(ERROR) << "Call rtMallocHostSharedMemory failed";
    return false;
  }
  mem_info.fd = output_para.fd;
  mem_info.host_address = output_para.ptr;
  mem_info.device_address = output_para.devPtr;
  return true;
}

bool RdmaKernel::HostDeAllocate(SharedMemInfo &mem_info) {
  rtFreeHostSharedMemoryIn free_para = {mem_info.shm_name.c_str(), static_cast<uint32_t>(mem_info.mem_size),
                                        mem_info.fd, mem_info.host_address, mem_info.device_address};
  rtError_t rt_ret = rtFreeHostSharedMemory(&free_para);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Call rtFreeHostSharedMemory failed";
    return false;
  }
  return true;
}
bool RdmaKernel::RemoteRead(std::vector<HcomRemoteAccessAddrInfo> &addrInfos) {
  // mem_info.host_address  host embedding table address  待初始化
  // mem_info.device_address  host embeddinng table device address (virtual)
  // mem_info.mem_size embedding table bytes (uint32_t)
  // MemRegAddr  mem_info.device_address 和 local device的注册 (与算子无关) 先注册后映射
  // addrInfos  mem_info.device_address 和 local device的映射 (与算子相关)

  auto handle = HcomExecutorManager::GetInstance().handle();
  auto EnqueueRemoteAccess =
    (HcclResult(*)(const string &, const vector<HcomRemoteAccessAddrInfo> &,
                   std::function<void(HcclResult status)>))dlsym(handle, "EnqueueRemoteAccess");
  if (EnqueueRemoteAccess == nullptr) {
    MS_LOG(ERROR) << "Failed to invoke EnqueueRemoteAccess hcom unknown node function.";
    if (dlclose(handle) != 0) {
      MS_LOG(ERROR) << "Failed to close handle";
    }
    return false;
  }
  auto callback = [this](HcclResult status) {
    if (status != HCCL_SUCCESS) {
      MS_LOG(ERROR) << "Call HcomExcutorInitialize failed, ret: " << status;
    }
    std::lock_guard<std::mutex> lock(this->rdma_mutex_);
    this->cond_.notify_all();
    MS_LOG(INFO) << "rdma callback success.";
  };

  auto hccl_ret = EnqueueRemoteAccess("HcomRemoteRead", addrInfos, callback);
  if (hccl_ret != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call EnqueueRemoteAccess failed";
    return false;
  }
  std::unique_lock<std::mutex> ulock(rdma_mutex_);
  cond_.wait(ulock);
  MS_LOG(INFO) << "Execute success";
  return true;
}

std::vector<TaskInfoPtr> RdmaKernel::GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                                const std::vector<AddressPtr> &, uint32_t) {
  return {};
}

bool HcomExecutorManager::Initialize() {
  if (initialized_) {
    return true;
  }
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (!context->get_param<bool>(MS_CTX_ENABLE_HCCL)) {
    return true;
  }
  initialized_ = true;
  MS_LOG(INFO) << "Start Initialize Hccl rdma";
  handle_ = dlopen(kHcomGraphAdaptorPath, RTLD_NOW | RTLD_GLOBAL);
  if (handle_ == nullptr) {
    MS_LOG(ERROR) << "dlopen failed, path:" << kHcomGraphAdaptorPath;
    return false;
  }

  auto HcomExecutorInitialize = (HcclResult(*)())dlsym(handle_, "HcomExcutorInitialize");
  if (HcomExecutorInitialize == nullptr) {
    MS_LOG(ERROR) << "dlsym HcomExecutorInitialize failed";
    return false;
  }

  HcclResult hccl_ret = HcomExecutorInitialize();
  if (hccl_ret == HCCL_E_PTR) {
    MS_LOG(WARNING) << "Hccl comm is null, hcom executor initialize is not required";
  } else if (hccl_ret == HCCL_SUCCESS) {
    MS_LOG(INFO) << "Hcom rdma Initialize success";
  } else {
    MS_LOG(ERROR) << "Hcom rdma Initialize failed";
    return false;
  }
  return true;
}

bool HcomExecutorManager::Finalize() {
  if (!initialized_) {
    return true;
  }
  auto HcomExecutorFinalize = (HcclResult(*)())dlsym(handle_, "HcomExcutorFinalize");
  if (HcomExecutorFinalize == nullptr) {
    MS_LOG(ERROR) << "Fail to dlsym HcomExecutorFinalize";
    return false;
  }
  HcclResult hccl_ret = HcomExecutorFinalize();
  if (hccl_ret != HCCL_SUCCESS) {
    MS_LOG(ERROR) << "Hcom rdma Finalize failed";
    return false;
  }
  if (dlclose(handle_) != 0) {
    MS_LOG(ERROR) << "Failed to close hcom handle";
    return false;
  }
  MS_LOG(INFO) << "Hccl rdma Finalize success";
  return true;
}
}  // namespace kernel
}  // namespace mindspore
