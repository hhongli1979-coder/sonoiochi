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
#include <memory>
#include "plugin/device/ascend/kernel/internal/prompt_flash_attention.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
namespace mindspore {
namespace kernel {
InternalPromptFlashAttention::~InternalPromptFlashAttention(){
  device::ascend::AscendMemoryPool::GetInstance().FreeDeviceMem(&layer_id_addr_);
  layer_id_addr_ = nullptr;
}
internal::OpParamPtr InternalPromptFlashAttention::CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                                           const std::vector<KernelTensor *> &outputs) {
  internal::OpParamPtr param_ptr = std::make_shared<internal::OpParam>();
  param_ptr->opId = internal::OpId::PromptFlashAttention;
  internal::MixParam prompt_flash_attention_param;

  prompt_flash_attention_param.mixType = internal::MixParam::MixType::MIX_UNPAD_FLASH_ATTENTION_ND;
  prompt_flash_attention_param.kvHead = static_cast<int32_t>(GetValue<int64_t>(primitive_->GetAttr("num_key_value_heads")));
  prompt_flash_attention_param.headSize = static_cast<int32_t>(GetValue<int64_t>(primitive_->GetAttr("num_heads")));
  prompt_flash_attention_param.tor = GetValue<float>(primitive_->GetAttr("scale_value"));

  auto actual_q_lens = inputs.at(5);
  if(actual_q_lens && actual_q_lens->dtype_id() == TypeId::kNumberTypeInt64){
    auto qSeqLen = actual_q_lens->GetValue<std::vector<int64_t>>().value();
    for(auto it : qSeqLen){
      prompt_flash_attention_param.qSeqLen.emplace_back(it);
    }
  }else{
    auto q_shape = inputs.at(0)->GetShapeVector();
    for(int64_t i=0;i<q_shape[0];i++){
      prompt_flash_attention_param.qSeqLen.emplace_back(q_shape[1]);
    }
  }

  auto actual_kv_lens = inputs.at(6);
  if(actual_kv_lens && actual_kv_lens->dtype_id() == TypeId::kNumberTypeInt64){
    auto kvSeqLen = actual_kv_lens->GetValue<std::vector<int64_t>>().value();
    for(auto it : kvSeqLen){
      prompt_flash_attention_param.kvSeqLen.emplace_back(it);
    }
  }else{
    auto kv_shape = inputs.at(1)->GetShapeVector();
    for(int64_t i=0;i<kv_shape[0];i++){
      prompt_flash_attention_param.kvSeqLen.emplace_back(kv_shape[1]);
    }
  }

  //create the addr for input of layer_id
  int32_t layer_id = 0;
  device::ascend::AscendMemoryPool::GetInstance().AllocDeviceMem(sizeof(int32_t), &layer_id_addr_);
  auto ret = aclrMemcpy(layer_id_addr_,sizeof(int32_t),&layer_id,sizeof(int32_t),ACL_MEMCPY_HOST_TO_DEVICE);
  if(ret!=0){
    MS_LOG(EXCEPTION) << "create layer_id_addr_ fail!";
  }
  param_ptr->specificParam = prompt_flash_attention_param;
  return param_ptr;
}

void InternalPromptFlashAttention::SetInOutIdx() {
  inputsIdxMap_[0] = 0;
  inputsIdxMap_[1] = 1;
  inputsIdxMap_[2] = 2;
  //reserved parame for layer_id
  inputsIdxMap_[12] = 3;
  inputsIdxMap_[3] = 4;
  outputsIdxMap_[0] = 0;
}

int InternalPromptFlashAttention::Build(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto param = CreateOpParam(inputs, outputs);
  impl_ = internal::CreateInternalKernelImpl(param);

  // abstract validation info from inputs
  internal::ValidateInfo info;
  info.input_num_ = inputsIdxMap_.size();
  info.output_num_ = outputsIdxMap_.size();
  for (auto iter = inputsIdxMap_.begin(); iter != inputsIdxMap_.end(); iter++) {
    //insert input of layer_id
    if(iter->second==3){
      info.input_dtype_.emplace_back(internal::TensorDType::TENSOR_DTYPE_INT32);
      info.input_format_.emplace_back(internal::TensorFormat::TENSOR_FORMAT_ND);
      continue;
    }
    info.input_dtype_.emplace_back(InternalKernelUtils::ToInternalDType(inputs[iter->first]->dtype_id()));
    info.input_format_.emplace_back(InternalKernelUtils::ToInternalFormat(inputs[iter->first]->format()));
  }
  for (auto iter = outputsIdxMap_.begin(); iter != outputsIdxMap_.end(); iter++) {
    info.output_dtype_.emplace_back(InternalKernelUtils::ToInternalDType(outputs[iter->first]->dtype_id()));
    info.output_format_.emplace_back(InternalKernelUtils::ToInternalFormat(outputs[iter->first]->format()));
  }
  impl_->Init(info);
  for (auto iter = inputsIdxMap_.begin(); iter != inputsIdxMap_.end(); iter++) {
    //insert input of layer_id
    if(iter->second==3){
      internal_tensor->desc.format = internal::TensorFormat::TENSOR_FORMAT_ND;
      internal_tensor->desc.dtype = internal::TensorDType::TENSOR_DTYPE_INT32;
      internal_tensor->desc.dims = internal::VecToSVec<int64_t>({1});
      internal_tensor->data = layer_id_addr_; 
      continue; 
    }
    InternalKernelUtils::ToInternalTensor(inputs_[iter->second], inputs[iter->first]);
    //reshape q: [B,S,H]->[B*S,H]
    if(iter->second==0){
      std::vector<int64_t> q_shape = inputs[iter->first]->GetShapeVector();
      std::vector<int64_t> re_shape(2);
      re_shape[0] = q_shape[0]*q_shape[1];
      re_shape[1] = q_shape[2];
      inputs_[iter->second]->desc.dims = internal::VecToSVec<int64_t>(re_shape);
    }
    //reshape k and v: [B,S,H] -> [layer,B,S,H]
    if(iter->second==1 || iter->second==2){
      std::vector<int64_t> kv_shape = inputs[iter->first]->GetShapeVector();
      std::vector<int64_t> re_shape(4);
      re_shape[0] = 1;
      for(int i=0;i<3;i++){
        re_shape[i+1] = kv_shape[i];
      }
      inputs_[iter->second]->desc.dims = internal::VecToSVec<int64_t>(re_shape);
    }
  }
  impl_->SetInputs(inputs_);

  return 0;
}

bool InternalPromptFlashAttention::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                               const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  for (auto iter = inputsIdxMap_.begin(); iter != inputsIdxMap_.end(); ++iter) {
    //skip layer_id
    if(iter->second==3){
      continue;
    }
    inputs_[iter->second]->data = inputs[iter->first]->device_ptr();
  }
  impl_->SetInputs(inputs_);
  impl_->SetStream(stream_ptr);
  std::vector<internal::DeviceRawBuf> ws_raw_bufs(workspace.size());
  for (size_t i = 0; i < workspace.size(); ++i) {
    ws_raw_bufs[i] = InternalKernelUtils::ToDeviceRawBuf(workspace[i]);
  }
  impl_->SetWorkSpace(ws_raw_bufs);
  for (auto iter = outputsIdxMap_.begin(); iter != outputsIdxMap_.end(); ++iter) {
    InternalKernelUtils::ToInternalTensor(outputs_[iter->second], outputs[iter->first]);
  }
  impl_->SetOutputs(outputs_);
  impl_->Launch();
  return true;
}

MS_INTERNAL_KERNEL_FACTORY_REG(PromptFlashAttention, InternalPromptFlashAttention);
}  // namespace kernel
}  // namespace mindspore
