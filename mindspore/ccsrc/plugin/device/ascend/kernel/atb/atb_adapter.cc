/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/atb/atb_adapter.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

namespace mindspore::device::ascend {
namespace {
atb::Tensor GetAtbTensor(mindspore::kernel::KernelTensor *kernel_tensor) {
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  atb::Tensor tensor;
  if (kernel_tensor == nullptr) {
    return tensor;
  }
  const auto &shape = kernel_tensor->GetShapeVector();
  const auto shape_size = shape.size();
  tensor.desc.dtype = AclConverter::ConvertType(kernel_tensor->dtype_id());
  tensor.desc.format = ACL_FORMAT_ND;
  tensor.desc.shape.dimNum = shape_size;
  for (size_t i = 0; i < shape_size; i++) {
    tensor.desc.shape.dims[i] = shape[i];
  }
  tensor.dataSize = kernel_tensor->size();
  tensor.deviceData = kernel_tensor->device_ptr();
  // only contiguous tensor is supported now.
  const auto &storage_info = kernel_tensor->tensor_storage_info();
  if (storage_info != nullptr && !storage_info->is_contiguous) {
    MS_LOG(EXCEPTION) << "Only contiguous tensor is supported in atb now.";
  }
  return tensor;
}

atb::Tensor GetAtbTensor(const tensor::TensorPtr &base_tensor) {
  MS_EXCEPTION_IF_NULL(base_tensor);
  atb::Tensor tensor;
  if (base_tensor == nullptr) {
    return tensor;
  }
  const auto &shape = base_tensor->shape();
  const auto shape_size = shape.size();
  tensor.desc.dtype = AclConverter::ConvertType(base_tensor->data_type());
  tensor.desc.format = ACL_FORMAT_ND;
  tensor.desc.shape.dimNum = shape_size;
  for (size_t i = 0; i < shape_size; i++) {
    tensor.desc.shape.dims[i] = shape[i];
  }
  tensor.dataSize = base_tensor->Size();
  auto device_address = base_tensor->device_address()->GetMutablePtr();
  if (device_address == nullptr) {
    MS_LOG(EXCEPTION) << "The device address is null, please allocate the device memory for tensor";
  }
  tensor.deviceData = device_address;
  // only contiguous tensor is supported now.
  const auto &storage_info = base_tensor->storage_info();
  if (storage_info != nullptr && !storage_info->is_contiguous) {
    MS_LOG(EXCEPTION) << "Only contiguous tensor is supported in atb now.";
  }
  return tensor;
}

void UpdateAddress(mindspore::kernel::KernelTensor *kernel_tensor, atb::Tensor *tensor) {
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  MS_EXCEPTION_IF_NULL(tensor);
  tensor->deviceData = kernel_tensor->device_ptr();
}
}  // namespace

static atb::Context *atb_context = nullptr;

ParamSetter &ParamSetter::Input(mindspore::kernel::KernelTensor *kernel_tensor) {
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  atb::Tensor tensor = GetAtbTensor(kernel_tensor);
  variant_pack.inTensors.push_back(std::move(tensor));
  return *this;
}

ParamSetter &ParamSetter::Input(std::optional<mindspore::kernel::KernelTensor *> kernel_tensor) {
  if (kernel_tensor.has_value()) {
    return Input(kernel_tensor.value());
  }
  return Input(nullptr);
}

ParamSetter &ParamSetter::Input(const tensor::TensorPtr &base_tensor) {
  MS_EXCEPTION_IF_NULL(base_tensor);
  atb::Tensor tensor = GetAtbTensor(base_tensor);
  variant_pack.inTensors.push_back(std::move(tensor));
  return *this;
}

ParamSetter &ParamSetter::Input(const std::optional<tensor::TensorPtr> &base_tensor) {
  if (base_tensor.has_value()) {
    return Input(base_tensor.value());
  }
  return Input(nullptr);
}

ParamSetter &ParamSetter::Output(mindspore::kernel::KernelTensor *kernel_tensor) {
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  atb::Tensor tensor = GetAtbTensor(kernel_tensor);
  variant_pack.outTensors.push_back(std::move(tensor));

  if (stream == nullptr) {
    size_t stream_id = kernel_tensor->stream_id();
    stream = device::ascend::AscendStreamMng::GetInstance().GetStream(stream_id);
  }
  return *this;
}

ParamSetter &ParamSetter::Output(std::optional<mindspore::kernel::KernelTensor *> kernel_tensor) {
  if (kernel_tensor.has_value()) {
    return Output(kernel_tensor.value());
  }
  return Output(nullptr);
}

ParamSetter &ParamSetter::Output(const tensor::TensorPtr &base_tensor) {
  MS_EXCEPTION_IF_NULL(base_tensor);
  atb::Tensor tensor = GetAtbTensor(base_tensor);
  variant_pack.outTensors.push_back(std::move(tensor));
  return *this;
}

ParamSetter &ParamSetter::Output(const std::optional<tensor::TensorPtr> &base_tensor) {
  if (base_tensor.has_value()) {
    return Output(base_tensor.value());
  }
  return Output(nullptr);
}

void ParamSetter::Update(const std::vector<mindspore::kernel::KernelTensor *> &inputs,
                         const std::vector<mindspore::kernel::KernelTensor *> &outputs) {
  for (size_t i = 0; i < input_ids.size(); ++i) {
    UpdateAddress(inputs[input_ids[i]], &(variant_pack.inTensors[i]));
  }
  for (size_t i = 0; i < output_ids.size(); ++i) {
    UpdateAddress(outputs[output_ids[i]], &(variant_pack.outTensors[i]));
  }
}

#include <chrono>
inline int64_t GetTime() {
  auto now_time = std::chrono::steady_clock::now();
  int64_t us_time_stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now_time.time_since_epoch()).count();
  return us_time_stamp;
}

inline std::chrono::steady_clock::time_point GetTime2() {
  auto now_time = std::chrono::steady_clock::now();
  return now_time;
  // int64_t us_time_stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now_time.time_since_epoch()).count();
  // return us_time_stamp;
}


uint64_t GetWorkSpaceSize(atb::Operation *op, const atb::VariantPack &variant_pack, aclrtStream stream) {
  MS_EXCEPTION_IF_NULL(op);
  MS_EXCEPTION_IF_NULL(stream);
  uint64_t workspace_size;
  static int32_t cnt = 0;
  static float total_time = 0.0;

  // if (cnt >= 10 && (cnt % 20000) == 0) {
  //   MS_LOG(ERROR) << "ATB Setup time(AVG): " << total_time / (cnt - 10) << " us";
  // }

  auto tp0 = GetTime2();
  auto ret = op->Setup(variant_pack, workspace_size, GetAtbContext(stream));
  auto tp1 = GetTime2();
  auto t0 = std::chrono::duration_cast<std::chrono::nanoseconds>(tp0.time_since_epoch()).count();
  auto t1 = std::chrono::duration_cast<std::chrono::nanoseconds>(tp1.time_since_epoch()).count();
  total_time += cnt >= 10 ? (t1 - t0) / 1000.0 : 0;
  cnt++;

  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Setup failed.";
  }
  return workspace_size;
}

void Launch(atb::Operation * const op, const atb::VariantPack &variant_pack, void * const workspace_ptr,
            const std::vector<size_t> &workpsace_size_list, const aclrtStream &stream) {
  MS_EXCEPTION_IF_NULL(op);
  static int32_t cnt = 0;
  static float total_time = 0.0;

  // if (cnt >= 10 && (cnt % 20000) == 0) {
  //   MS_LOG(ERROR) << "ATB Execute time(AVG): " << total_time / (cnt - 10) << " us";
  // }

  auto ctx = GetAtbContext(stream);
  auto tp0 = GetTime2();

  auto ret = op->Execute(variant_pack, reinterpret_cast<uint8_t *>(workspace_ptr), workpsace_size_list[0],
                         GetAtbContext(stream));
  auto tp1 = GetTime2();
  auto t0 = std::chrono::duration_cast<std::chrono::nanoseconds>(tp0.time_since_epoch()).count();
  auto t1 = std::chrono::duration_cast<std::chrono::nanoseconds>(tp1.time_since_epoch()).count();
  total_time += cnt >= 10 ? (t1 - t0) / 1000.0 : 0;
  cnt++;
  // MS_LOG(ERROR) << "ATB Execute time 2000 loop: " << (t1 - t0) / 1000.0 / 2000 << " us";
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Execute failed.";
  }
}

void Launch(atb::Operation *op, atb::VariantPack variant_pack, void *workspace_ptr, size_t workpsace_size,
            aclrtStream stream) {
  MS_EXCEPTION_IF_NULL(op);
  auto t0 = GetTime();
  auto ret =
    op->Execute(variant_pack, reinterpret_cast<uint8_t *>(workspace_ptr), workpsace_size, GetAtbContext(stream));
  auto t1 = GetTime();
  MS_LOG(ERROR) << "ATB Execute2 time: " << (t1 - t0) / 1000.0 << " us";
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Execute failed.";
  }
}

atb::Context *GetAtbContext(const aclrtStream &stream) {
  if (atb_context == nullptr) {
    auto create_status = atb::CreateContext(&atb_context);
    if (create_status != 0) {
      MS_LOG(EXCEPTION) << "Create atb context failed.";
    }
    auto set_status = atb_context->SetExecuteStream(stream);
    if (set_status != 0) {
      MS_LOG(EXCEPTION) << "Set atb context stream failed.";
    }
  }
  return atb_context;
}
}  // namespace mindspore::device::ascend
