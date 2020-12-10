#include "backend/kernel_compiler/rdma/RdmaEmbeddingLookUp.h"
#include <memory>

#include <dlfcn.h>
#include <vector>
#include "common/opskernel/ge_task_info.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace kernel {
bool RdmaEmbeddingLookUpKernel::Launch(const std::vector<AddressPtr> &inputs,
                                       const std::vector<AddressPtr> & /*workspace*/,
                                       const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  //  AscendMemoryPool::AllocDeviceMem((size_t)(indice_size * byte), &DeviceAddr_);
  MemRegisterAddr memRegAddrs[4];
  auto output_addr = reinterpret_cast<uint64_t>(outputs[0]->addr);
  memRegAddrs[0].addr = output_addr;
  memRegAddrs[0].length = indice_size_ * byte_;
  memRegAddrs[1].addr = reinterpret_cast<uint64_t>(mem_info_.device_address);
  memRegAddrs[1].length = mem_info_.mem_size;
  RdmaKernel::RemoteMemRegister(memRegAddrs, 2);
  HcomRemoteAccessAddrInfo addrInfo;
  for (uint64_t j = 0; j < indice_size_; ++j) {
    addrInfo.remotetRankID = rankId_;
    addrInfo.localAddr = output_addr + j * byte_;
    addrInfo.remoteAddr = reinterpret_cast<uint64_t>(mem_info_.device_address) + j * byte_;
    addrInfo.length = byte_;
    addrInfos_.push_back(addrInfo);
  }
  if (!RdmaKernel::RemoteRead(addrInfos_)) {
    MS_LOG(EXCEPTION) << "RdmaEmbeddingLookUpKernel execute failed";
    return false;
  }
  HcomExecutorManager::GetInstance().Finalize();
  RdmaKernel::HostDeAllocate(mem_info_);
  return true;
};

bool RdmaEmbeddingLookUpKernel::Init(const AnfNodePtr &anf_node) {  //分配host, 并注册。

  RdmaKernel::Init(anf_node);
  // char *groupName = nullptr;
  auto primitive = AnfAlgo::GetCNodePrimitive(anf_node);
  MS_EXCEPTION_IF_NULL(primitive);
  if (primitive->GetAttr("rank_id") != nullptr) {
    rankId_ = (uint32_t)GetValue<int64_t>(primitive->GetAttr("rank_id"));
  } else {
    MS_LOG(ERROR) << "Get rank_id fail, not support!";
    return false;
  }
  std::vector<size_t> shape_0 = AnfAlgo::GetInputDeviceShape(anf_node, 0);
  std::vector<size_t> shape_1 = AnfAlgo::GetInputDeviceShape(anf_node, 1);
  TypePtr type_ptr = TypeIdToType(AnfAlgo::GetInputDeviceDataType(anf_node, 0));
  size_t type_byte = GetTypeByte(type_ptr);
  byte_ = static_cast<uint64_t>(shape_0[1] * type_byte);
  table_size_ = static_cast<uint64_t>(shape_0[0]);
  indice_size_ = static_cast<uint64_t>(input_size_list_[1] / sizeof(int));
  mem_info_.op_name = "RdmaEmbeddingLookup";
  mem_info_.shm_name = "host_share_mem";
  mem_info_.mem_size = byte_ * table_size_;
  RdmaKernel::HostAllocate(mem_info_);
  HcomExecutorManager::GetInstance().Initialize();
  uint64_t float_size = mem_info_.mem_size / sizeof(float);
  for (int i = 0; i < static_cast<int>(float_size); ++i) {
    *((int *)(mem_info_.host_address) + i) = 2;
  }
  return true;
};

}  // namespace kernel
}  // namespace mindspore