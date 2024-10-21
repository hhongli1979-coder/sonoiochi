/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/dvm/dvm_kernel.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace kernel {
namespace {
void *WsAllocCallback(uint64_t size, void *user_data) {
  auto kernel = static_cast<DvmKernelAscend *>(user_data);
  void *dev_addr = nullptr;
  auto &device_address =
    kernel->workspace_.emplace_back(std::make_shared<device::ascend::AscendDeviceAddress>(dev_addr, size));
  kernel->device_context_->device_res_manager_->AllocateMemory(device_address.get(), kernel->stream_id_);
  return const_cast<void *>(device_address->GetPtr());
}
}  // namespace

std::unordered_map<TypeId, dvm::DType> DvmKernelAscend::types_map_ = {{kNumberTypeFloat16, dvm::DType::kFloat16},
                                                                      {kNumberTypeFloat32, dvm::DType::kFloat32},
                                                                      {kNumberTypeBFloat16, dvm::DType::kBFloat16},
                                                                      {kNumberTypeBool, dvm::DType::kBool},
                                                                      {kNumberTypeInt32, dvm::DType::kInt32}};

DvmKernelAscend::DvmKernelAscend() { kernel_.EagerReset(WsAllocCallback, this); }

DvmKernelAscend::~DvmKernelAscend() {
  for (auto load : inputs_) {
    delete load;
  }
}

dvm::NDObject *DvmKernelAscend::Input(const BaseTensorPtr &x) {
  auto device_addr = x->device_address();
  MS_EXCEPTION_IF_NULL(device_addr);
  auto xp = device_addr.get();
  // ops_map_ uses device_address as key, because BaseTensorPtr is not continuous, e.g. A is use by B, BaseTensorPtr
  // of A may be different from BaseTensorPtr of B's input, which will affect the relationship of dvm NDObject.
  auto iter = ops_map_.find(xp);
  if (iter == ops_map_.end()) {
    if (input_used_ == inputs_.size()) {
      inputs_.push_back(new Load());
    }
    auto load = inputs_[input_used_++];
    load->shape = x->shape();  // directly point to BaseTensor shape
    auto input_type = types_map_[x->data_type()];
    auto load_op = kernel_.Load(nullptr, &(load->shape), input_type);
    auto op = input_type == dvm::DType::kBFloat16 ? kernel_.Cast(load_op, dvm::DType::kFloat32) : load_op;
    load->op = load_op;
    ops_map_[xp] = op;
    inputs_tensor_.push_back(x);
    return op;
  }
  return iter->second;
}

void DvmKernelAscend::Output(const BaseTensorPtr &tensor, dvm::NDObject *obj) {
  auto device_addr = tensor->device_address();
  MS_EXCEPTION_IF_NULL(device_addr);
  ops_map_[device_addr.get()] = obj;
  outputs_.push_back(obj);
  outputs_tensor_.push_back(tensor);
}

void DvmKernelAscend::Flush() {
  if (outputs_.empty()) {
    Clear();
    DvmKernelManager::Instance().FreeKernel(this);
    return;
  }
  // Async
  pyboost::PyBoostUtils::DispatchRun(std::make_shared<runtime::DvmDeviceTask>([this]() {
    MS_LOG(DEBUG) << "Run device task dvm kernel start";
    {
      runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostDeviceTask,
                                         "MallocIO", false);
      reloc_entry_.reserve(input_used_);
      // Malloc for input tensors
      for (size_t i = 0; i < input_used_; ++i) {
        runtime::DeviceAddressUtils::MallocForInput(device_context_, inputs_tensor_[i], false);
        auto device_address = std::static_pointer_cast<device::DeviceAddress>(inputs_tensor_[i]->device_address());
        MS_EXCEPTION_IF_NULL(device_address);
        auto storage_info = device_address->GetTensorStorageInfo();
        auto offset_addr = storage_info ? storage_info->storage_offset : 0;
        reloc_entry_.emplace_back(
          inputs_[i]->op, static_cast<void *>(static_cast<uint8_t *>(device_address->GetMutablePtr()) + offset_addr));
      }
      // Malloc for output tensors
      bool has_store = false;
      for (size_t i = 0; i < outputs_.size(); ++i) {
        auto &tensor = outputs_tensor_[i];
        auto address = tensor->device_address();
        if (tensor.use_count() == 1 && address.use_count() <= 2) {
          continue;
        }
        auto device_address = std::static_pointer_cast<device::DeviceAddress>(address);
        if (device_address->GetPtr() == nullptr) {
          device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddMemInfo, "PyNative",
                                                         device::tracker::MemType::kPyNativeOutput,
                                                         device_address->GetSize(), device_address.get());
          if (!device_context_->device_res_manager_->AllocateMemory(device_address.get())) {
            MS_LOG(EXCEPTION) << "Allocate memory failed for dvm kernel outputs[" << i << "]";
          }
        }
        auto dst_type = types_map_[tensor->data_type()];
        kernel_.Store(device_address->GetMutablePtr(),
                      dst_type != kernel_.GetDType(outputs_[i]) ? kernel_.Cast(outputs_[i], dst_type) : outputs_[i]);
        has_store = true;
      }
      if (!has_store) {
        kernel_.EagerClear();
        Clear();
        DvmKernelManager::Instance().FreeKernel(this);
        return;
      }
    }
    static auto simu = !common::GetEnv(kSimulationLevel).empty();
    if (!simu) {
      // Codegen
      {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyBoostDeviceTask, "CodeGen", false);
        kernel_.EagerCodeGen(reloc_entry_.data(), reloc_entry_.size());
        // MS_LOG(WARNING) << "Dump: \n" << kernel_.Dump();
        // MS_LOG(WARNING) << "Dsa: \n" << kernel_.Das();
      }
      // Launch
      auto stream_ptr = device_context_->device_res_manager_->GetStream(stream_id_);
      runtime::OpExecutor::DispatchLaunchTask([this, stream_ptr]() {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyNativeLaunchTask, "FlushEager", false);
        kernel_.EagerLaunch(stream_ptr);
        kernel_.EagerClear();
        static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE) ||
                           MsContext::GetInstance()->get_param<std::string>(MS_CTX_DETERMINISTIC) == "ON";
        if (sync) {
          if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
            MS_LOG(EXCEPTION) << "SyncStream failed for dvm kernel";
          }
        } else {
          runtime::DeviceAddressUtils::ProcessCrossStreamAddress("dvm_kernel", device_context_, stream_id_,
                                                                 inputs_tensor_, outputs_tensor_);
        }
        Clear();
        DvmKernelManager::Instance().FreeKernel(this);
      });
    }
    MS_LOG(DEBUG) << "Run device task dvm kernel end";
  }));
}

MS_REGISTER_DVM_KERNEL(DvmKernelAscend);
}  // namespace kernel
}  // namespace mindspore
