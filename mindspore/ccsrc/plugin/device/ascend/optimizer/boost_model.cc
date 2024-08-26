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
#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include "plugin/device/ascend/optimizer/boost_model.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
#include "include/backend/device_address.h"
#include "plugin/device/ascend/hal/hardware/ascend_collective_comm_lib.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "llama/llama_impl.h"

namespace mindspore {
namespace kernel {
namespace {

bool IsDeviceTensor(mindspore::tensor::TensorPtr tensor) {
  auto addr = tensor->device_address();
  auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(addr);
  if ((device_address != nullptr) && (true || device_address->GetDeviceType() != device::DeviceType::kCPU)) {
    std::cout << "tensor " << tensor->name() << " has device data in " << device_address->GetPtr()
              << "size: " << device_address->GetSize() << std::endl;
    return true;
  }
  return false;
}

internal::Tensor *CreateInternalTensor(mindspore::tensor::TensorPtr tensor) {
  auto btensor = new internal::Tensor();
  btensor->desc.dtype = InternalKernelUtils::ToInternalDType(tensor->data_type());
  for (auto &val : tensor->shape_c()) {
    btensor->desc.dims.push_back(val);
  }
  if (IsDeviceTensor(tensor)) {
    btensor->data = tensor->data_c();
  } else {
    btensor->hostData = tensor->data_c();
  }
  btensor->dataSize = tensor->Size();
  return btensor;
}

TypeId ToMSDType(internal::TensorDType dtype) {
  switch (dtype) {
    // float data type
    case internal::TensorDType::TENSOR_DTYPE_FLOAT16:
      return kNumberTypeFloat16;
    case internal::TensorDType::TENSOR_DTYPE_BF16:
      return kNumberTypeBFloat16;
    case internal::TensorDType::TENSOR_DTYPE_FLOAT:
      return kNumberTypeFloat32;
    case internal::TensorDType::TENSOR_DTYPE_DOUBLE:
      return kNumberTypeDouble;
    // int data type
    case internal::TensorDType::TENSOR_DTYPE_INT32:
      return kNumberTypeInt32;
    case internal::TensorDType::TENSOR_DTYPE_UINT32:
      return kNumberTypeUInt32;
    case internal::TensorDType::TENSOR_DTYPE_INT16:
      return kNumberTypeInt16;
    case internal::TensorDType::TENSOR_DTYPE_UINT16:
      return kNumberTypeUInt16;
    case internal::TensorDType::TENSOR_DTYPE_INT8:
      return kNumberTypeInt8;
    case internal::TensorDType::TENSOR_DTYPE_UINT8:
      return kNumberTypeUInt8;
    case internal::TensorDType::TENSOR_DTYPE_INT64:
      return kNumberTypeInt64;
    case internal::TensorDType::TENSOR_DTYPE_UINT64:
      return kNumberTypeUInt64;
    // complex data type
    case internal::TensorDType::TENSOR_DTYPE_COMPLEX64:
      return kNumberTypeComplex64;
    case internal::TensorDType::TENSOR_DTYPE_COMPLEX128:
      return kNumberTypeComplex128;
      // other data type
    case internal::TensorDType::TENSOR_DTYPE_BOOL:
      return kNumberTypeBool;
    case internal::TensorDType::TENSOR_DTYPE_STRING:
      return kObjectTypeString;
    default:
      return kTypeUnknown;
  }
}

mindspore::tensor::TensorPtr CreateMSTensor(internal::Tensor *tensor) {
  TypeId data_type = ToMSDType(tensor->desc.dtype);
  ShapeVector shape;
  copy(tensor->desc.dims.begin(), tensor->desc.dims.end(), back_inserter(shape));
  void *data = tensor->hostData;
  size_t data_len = tensor->dataSize;
  auto btensor = std::make_shared<mindspore::tensor::Tensor>(data_type, shape, data, data_len);
  return btensor;
}
}  // namespace

void BoostModel::init_data(const llama_data &data) {
  std::cout << "Boost init_data" << std::endl;
  auto param = std::make_shared<internal::OpLlamaModelParam>();
  param->opName = "LLama";
  std::string group{device::ascend::kHCCLGlobalGroupName};
  auto &collect = device::ascend::AscendCollectiveCommLib::GetInstance();
  auto comm = collect.HcclCommunicator(group);
  if (comm == nullptr) {
    MS_LOG(ERROR) << "hccl was not initilaized";
  }
  param->hcom_ = comm;
  param->batch_size_ = data.batch_size;
  param->seq_length_ = data.seq_length;
  param->head_num_ = data.num_heads;
  param->kv_head_num_ = data.kv_head_num;
  param->hidden_size_ = data.hidden_size;
  param->num_layers_ = data.num_layers;
  param->ln_eps_ = data.rms_norm_eps;
  param->vocab_size_ = data.vocab_size;
  param->multiple_of_ = data.multiple_of;
  llama_ = std::make_shared<internal::LlamaImpl>(param);
}

void BoostModel::init() {
  auto llama = std::static_pointer_cast<internal::LlamaImpl>(llama_);
  internal::ValidateInfo info;
  info.input_num_ = 2;
  info.output_num_ = 1;
  for (size_t i = 0; i < info.input_num_; i++) {
    info.input_dtype_.push_back(internal::TensorDType::TENSOR_DTYPE_INT32);
    info.input_format_.push_back(internal::TensorFormat::TENSOR_FORMAT_ND);
  }
  for (size_t i = 0; i < info.output_num_; i++) {
    info.output_dtype_.push_back(internal::TensorDType::TENSOR_DTYPE_FLOAT);
    info.output_format_.push_back(internal::TensorFormat::TENSOR_FORMAT_ND);
  }
  llama->Init(info);
}

std::vector<mindspore::tensor::TensorPtr> BoostModel::forward(const std::vector<mindspore::tensor::TensorPtr> &vec) {
  std ::cout << " BoostModel::forward" << std ::endl;
  auto llama = std::static_pointer_cast<internal::LlamaImpl>(llama_);
  std::vector<mindspore::tensor::TensorPtr> outvec;
  auto &invec = llama->get_inputs();
  if (invec.size() != vec.size()) {
    std::cout << "input size do not match model:" << invec.size() << " actual:" << vec.size() << std::endl;
  }
  for (size_t i = 0; i < vec.size(); i++) {
    auto &tensor = vec.at(i);
    auto *data = tensor->data_c();
    auto &btensor = invec.at(i);
    if (IsDeviceTensor(tensor)) {
      btensor->data = data;
    } else {
      btensor->hostData = data;
    }
    btensor->desc.dims.clear();
    for (auto &val : tensor->shape_c()) {
      btensor->desc.dims.push_back(val);
    }
  }
  llama->Launch();
  auto &outputs = llama->get_outputs();
  for (auto &t : outputs) {
    auto tensor = CreateMSTensor(t);
    outvec.push_back(tensor);
  }
  return outvec;
}

int BoostModel::set_weight(const std::map<std::string, mindspore::tensor::TensorPtr> &map) {
  auto llama = std::static_pointer_cast<internal::LlamaImpl>(llama_);
  auto converted_map = new std::map<std::string, internal::Tensor *>();
  for (auto &item : map) {
    auto &name = item.first;
    auto tensor = item.second;
    auto btensor = CreateInternalTensor(tensor);
    (*converted_map)[name] = btensor;
  }
  std::cout << "calling llama set weight" << std::endl;
  llama->SetupWeights(converted_map);
  init();
  return 0;
}

int BoostModel::add_flags(bool is_first, bool training) {
  auto llama = std::static_pointer_cast<internal::LlamaImpl>(llama_);
  llama->SetIsFIrstIter(is_first);
  return 0;
}
MS_BOOST_MODEL_FACTORY_REG(llama, BoostModel);
}  // namespace kernel
}  // namespace mindspore
