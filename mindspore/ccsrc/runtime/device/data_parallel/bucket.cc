//
// Created by jojo on 1/23/21.
//

#include "runtime/device/data_parallel/bucket.h"

#include "runtime/device/memory_manager.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/device/kernel_runtime_manager.h"
#include "runtime/device/ascend/ascend_memory_pool.h"
#include "runtime/device/data_parallel/tensor_event_manager.h"
#include "utils/profile.h"

namespace mindspore::device {
Bucket::~Bucket() {}

void Bucket::AddGradTensor(const tensor::TensorPtr &tensor) {
  if (grad_tensor_list_.size() >= bucket_size_) {
    MS_LOG(EXCEPTION) << "bucket is full";
  }
  grad_tensor_list_.emplace_back(tensor);
  if (grad_tensor_list_.size() > bucket_size_) {
    MS_LOG(EXCEPTION) << "too many tensor add to the bucket, bucket_size_:" << bucket_size_
                      << " total tensor size:" << grad_tensor_list_.size();
  }
  MS_LOG(INFO) << "current bucket tensors size:" << grad_tensor_list_.size();
  // bucket is full, start to launch allreduce
  if (grad_tensor_list_.size() == bucket_size_) {
    full_ = true;
  }
}

void Bucket::Launch() {
  auto stub1 = GetTime();
  if (grad_tensor_list_.size() != bucket_size_) {
    MS_LOG(EXCEPTION) << "Bucket is not full, grad_tensor_list_ size:" << grad_tensor_list_.size()
                      << " bucket_size_:" << bucket_size_;
  }
  MS_LOG(INFO) << "Bucket is full, start to launch AllReduce";
  LaunchWaitEvent();
  auto stub2 = GetTime();
  AllocateAllReduceAddr();
  auto stub3 = GetTime();
  CopyTensorToContiguousMemory();
  auto stub4 = GetTime();
  LaunchAllReduce();
  auto stub5 = GetTime();
  LaunchRecordEvent();
  auto stub6 = GetTime();
  UpdateTensorAddr();
  auto stub7 = GetTime();
  // pass event to the tensor
  auto device_event = std::make_shared<DeviceEvent>(DeviceEvent{record_event_, false});
  for (auto &tensor : grad_tensor_list_) {
    TensorEventManager::GetInstance().SaveTensorToEventMsg(tensor->id(), device_event);
  }
  auto stub8 = GetTime();

  MS_LOG(ERROR) << "cost stub2:" << (stub2 - stub1) * 1e6 << " stub3:" << (stub3 - stub2) * 1e6
                << " stub4:" << (stub4 - stub3) * 1e6 << " stub5:" << (stub5 - stub4) * 1e6
                << " stub6:" << (stub6 - stub5) * 1e6 << " stub7:" << (stub7 - stub6) * 1e6
                << " stub8:" << (stub8 - stub7) * 1e6 << " us";
}

// TODO: float16 grad cast to float32 grad

void Bucket::AllocateAllReduceAddr() {
  // Check bucket is full
  if (grad_tensor_list_.size() != bucket_size_) {
    MS_LOG(EXCEPTION) << "grad tensor list size:" << grad_tensor_list_.size()
                      << " is not equal to bucket size:" << bucket_size_;
  }

  auto total_size = 0;
  std::vector<DeviceAddressPtr> device_addres_list;
  std::vector<size_t> align_size_list;
  std::vector<size_t> origin_size_list;
  for (auto &tensor : grad_tensor_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    tensor_type_list_.emplace_back(tensor->data_type());
    DeviceAddressPtr device_address = std::dynamic_pointer_cast<DeviceAddress>(tensor->device_address());
    auto origin_size = device_address->GetSize();
    auto align_size = MemoryManager::GetCommonAlignSize(origin_size);
    origin_size_list.emplace_back(origin_size);
    align_size_list.emplace_back(align_size);
    total_size += align_size;
    memcpy_input_addrs_.emplace_back(static_cast<uint8_t *>(device_address->GetMutablePtr()),
                                     device_address->GetSize());
  }

  total_size_ = total_size;

  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto runtime_instance = device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id);
  // AllReduce input output addr need to clear zero
  ar_input_addr_ = runtime_instance->MallocCommunicationMemFromMemPool(total_size);
  ar_output_addr_ = runtime_instance->MallocCommunicationMemFromMemPool(total_size);

  // generate memecpy output addr
  uint8_t *memcpy_output = ar_input_addr_;
  for (size_t i = 0; i < bucket_size_; ++i) {
    memcpy_output_addrs_.emplace_back(memcpy_output, origin_size_list[i]);
    memcpy_output += align_size_list[i];
  }

  // store output tensor addr
  uint8_t *tensor_output = ar_output_addr_;
  for (size_t i = 0; i < bucket_size_; ++i) {
    new_tensor_output_addrs_.emplace_back(tensor_output);
    tensor_output += align_size_list[i];
  }
}

void Bucket::UpdateTensorAddr() {
  if (grad_tensor_list_.size() != bucket_size_ || new_tensor_output_addrs_.size() != bucket_size_) {
    MS_LOG(EXCEPTION) << "grad_tensor_list size:" << grad_tensor_list_.size()
                      << " tensor output addr size:" << new_tensor_output_addrs_.size()
                      << " bucket size:" << bucket_size_;
  }

  for (size_t i = 0; i < bucket_size_; ++i) {
    auto &tensor = grad_tensor_list_[i];
    auto device_address = std::dynamic_pointer_cast<DeviceAddress>(tensor->device_address());
    // release old addr and manage addr by this Bucket.
    auto origin_dev_ptr = device_address->GetMutablePtr();
    ascend::AscendMemoryPool::GetInstance().FreeTensorMem(origin_dev_ptr);
    device_address->from_mem_pool_ = false;
    device_address->set_ptr(new_tensor_output_addrs_[i]);
  }
}

void Bucket::Release() {
  MS_LOG(INFO) << "Clear bucket:" << id_;
  grad_tensor_list_.clear();
  new_tensor_output_addrs_.clear();
  memcpy_input_addrs_.clear();
  memcpy_output_addrs_.clear();
  tensor_type_list_.clear();
  FreeDeviceMem();
  full_ = false;
}
}  // namespace mindspore::device
