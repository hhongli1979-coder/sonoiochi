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
#include <include/errorcode.h>
#include "hiai_model_kernel.h"
#include "third_party/securec/src/memcpy_s.c"
#include "litert/cxx_api/tensor/tensor_impl.h"
#include "include/api/data_type.h"

namespace mindspore {
int HIAIModelKernel::Prepare() {
  model_manager_client_ = std::make_shared<hiai::AiModelMngerClient>();
  model_builder = std::make_shared<hiai::AiModelBuilder>(model_manager_client_);
  auto client_ret = model_manager_client_->Init(nullptr);  // sync mode
  if (client_ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Init modelBuilder Failed!";
    return lite::RET_ERROR;
  }
  // Build Model
  int build_ret = Build(hiai_model_buffer_, hiai_model_size_);
  if (build_ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Build OMModelBuffer failed.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "HIAIModelKernel build OM model buffer success.";
  return lite::RET_OK;
}

int HIAIModelKernel::Build(uint8_t *model_data, size_t model_data_length) {
  MS_LOG(INFO) << "HIAIModelKernel Build Function start.";
  MS_CHECK_TRUE_RET(model_data_length != 0, kLiteError);
  if (model_data == nullptr) {
    MS_LOG(ERROR) << "model_data is invalid.";
    return lite::RET_ERROR;
  }
  void *hiai_modelData = model_data;
  if (frequency_type_ == -1 || device_type_ == -1) {
    MS_LOG(ERROR) << "Create model description falied. Current frequency_type_ is :" << frequency_type_
                  << ", device_type_:" << device_type_ << ".";
    return lite::RET_ERROR;
  }
  std::vector<std::shared_ptr<hiai::AiModelDescription>> model_descs;
  std::unordered_map<std::shared_ptr<hiai::AiModelBuilder>, hiai::MemBuffer *> builder_buffer_map;
  MS_LOG(INFO) << "Create model description: version:" << model_manager_client_->GetVersion() << ", frequency_type_ is "
               << frequency_type_ << ", device_type_ is " << device_type_ << ".";
  std::shared_ptr<hiai::AiModelDescription> model_desc =
    std::make_shared<hiai::AiModelDescription>(model_name_, frequency_type_, 0, 1, device_type_);
  model_descs.push_back(model_desc);
  auto model_buffer = model_builder->InputMemBufferCreate(hiai_modelData, model_data_length);
  if (model_buffer == nullptr) {
    MS_LOG(ERROR) << "Hiai Model Builder input memory buffer create failed, model data size:" << model_data_length;
    return lite::RET_ERROR;
  }
  builder_buffer_map.insert({model_builder, model_buffer});
  model_desc->SetModelBuffer(model_buffer->GetMemBufferData(), model_buffer->GetMemBufferSize());
  MS_LOG(INFO) << "Hiai Model Builder set model buffer success.";

  if (!model_descs.empty()) {
    auto load_ret = model_manager_client_->Load(model_descs);
    if (load_ret != hiai::AI_SUCCESS) {
      for (auto it : builder_buffer_map) {
        it.first->MemBufferDestroy(it.second);
      }
      builder_buffer_map.clear();
      MS_LOG(ERROR) << "Hiai Client load model failed and clear Hiai model buffer.";
      return lite::RET_ERROR;
    }
    MS_LOG(INFO) << "Hiai Client load model success.";
    model_descs.clear();
  }
  // Init Hiai IO tensor
  if (InitHiaiIOTensors() != lite::RET_OK) {
    MS_LOG(ERROR) << "Hiai kernel InitHiaiIOTensors failed.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "Hiai NNRT kernel init Hiai IO tensor and load model success.";
  return lite::RET_OK;
}

int HIAIModelKernel::InitHiaiIOTensors() {
  std::vector<hiai::TensorDimension> input_dimension;
  std::vector<hiai::TensorDimension> output_dimension;
  if (model_manager_client_ == nullptr) {
    MS_LOG(ERROR) << "client is nullptr.";
    return lite::RET_ERROR;
  }
  auto get_io_dim_ret = model_manager_client_->GetModelIOTensorDim(model_name_, input_dimension, output_dimension);
  if (get_io_dim_ret != hiai::AI_SUCCESS) {
    MS_LOG(ERROR) << "Get model input and output tensor dims failed." << get_io_dim_ret;
    return lite::RET_ERROR;
  }
  MS_LOG(DEBUG) << "Input NCHW :" << input_dimension[0].GetNumber() << " " << input_dimension[0].GetChannel() << " "
                << input_dimension[0].GetHeight() << " " << input_dimension[0].GetWidth();
  MS_LOG(DEBUG) << "Output NCHW :" << output_dimension[0].GetNumber() << " " << output_dimension[0].GetChannel() << " "
                << output_dimension[0].GetHeight() << " " << output_dimension[0].GetWidth();
  auto in_tensor_ret = UpdateInputTensorVec(input_dimension);
  if (in_tensor_ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Update input tensor vector failed. " << in_tensor_ret;
    return lite::RET_ERROR;
  }
  auto out_tensor_ret = UpdateOutputTensorVec(output_dimension);
  if (out_tensor_ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Update output tensor vector failed. " << out_tensor_ret;
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

int HIAIModelKernel::UpdateInputTensorVec(const std::vector<hiai::TensorDimension> &input_dimension) {
  if (input_dimension.empty()) {
    MS_LOG(ERROR) << "Hiai input tensor dimension is empty.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "Hiai input_dimension size:" << input_dimension.size();
  for (const auto &inDim : input_dimension) {
    std::shared_ptr<hiai::AiTensor> input = std::make_shared<hiai::AiTensor>();
    if (input->Init(&inDim) != hiai::AI_SUCCESS) {
      MS_LOG(ERROR) << "Input AiTensor init failed.";
      return lite::RET_ERROR;
    }
    hiai_inputs_tensors_.push_back(input);
  }
  if (hiai_inputs_tensors_.empty()) {
    MS_LOG(ERROR) << "Hiai input tensor is empty.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "After UpdateInputTensorVec hiai_inputs_tensors_ size:" << hiai_inputs_tensors_.size();
  return lite::RET_OK;
}

int HIAIModelKernel::UpdateOutputTensorVec(const std::vector<hiai::TensorDimension> &output_dimension) {
  if (output_dimension.empty()) {
    MS_LOG(ERROR) << "output_dimension_ is empty.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "Hiai output_dimension size:" << output_dimension.size();
  for (const auto &outDim : output_dimension) {
    std::shared_ptr<hiai::AiTensor> output = std::make_shared<hiai::AiTensor>();
    int ret = output->Init(&outDim);
    if (ret != hiai::AI_SUCCESS) {
      return lite::RET_ERROR;
    }
    hiai_outputs_tensors_.push_back(output);
  }
  if (hiai_outputs_tensors_.empty()) {
    MS_LOG(ERROR) << "Hiai output tensor is empty.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "After UpdateOutputTensorVec hiai_outputs_tensors_ size:" << hiai_outputs_tensors_.size();
  return lite::RET_OK;
}

int HIAIModelKernel::Execute() {
  // Get MS INPUT Tensors
  MS_LOG(INFO) << "Before HIAI Kernel execute, MSTensor need to be converted to HiaiTensor. Inputs_ size: "
               << inputs_.size() << ", outputs_ size: " << outputs_.size();
  for (auto &tensor : inputs_) {
    MS_LOG(DEBUG) << "Input Tensor:" << tensor.Name() << " shape:" << tensor.Shape() << " size:" << tensor.DataSize();
  }
  for (auto &tensor : outputs_) {
    MS_LOG(DEBUG) << "Output Tensor:" << tensor.Name() << " shape:" << tensor.Shape() << " size:" << tensor.DataSize();
  }
  auto ms_hiai_ret = ConvertMSTensorToHiaiTensor();
  if (ms_hiai_ret != lite::RET_OK) {
    MS_LOG(ERROR) << "ConvertMSTensorToHiaiTensor failed.";
    return lite::RET_ERROR;
  }
  auto predict_ret = Predict();
  if (predict_ret != hiai::AI_SUCCESS) {
    MS_LOG(ERROR) << "HIAIModelKernel Predict failed.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "HIAIModelKernel predict model success.";
  auto hiai_ms_ret = ConvertHiaiTensorToMSTensor();
  if (hiai_ms_ret != lite::RET_OK) {
    MS_LOG(ERROR) << "ConvertHiaiTensorToMSTensor failed.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "HIAI Kernel predict done, and convert HiaiTensor to MSTensor success.";
  return lite::RET_OK;
}

int HIAIModelKernel::Predict() {
  hiai::AiContext context;
  std::string key = "model_name";
  std::string value = model_name_;
  context.AddPara(key, value);
  int32_t iStamp;
  if (model_manager_client_ == nullptr) {
    MS_LOG(ERROR) << "Hiai client is nullptr.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "hiai input tensor size:" << hiai_inputs_tensors_.size()
               << " output tensor num:" << hiai_outputs_tensors_.size()
               << " output tensor buffer:" << hiai_outputs_tensors_[0]->GetBuffer()
               << " datasize:" << hiai_outputs_tensors_[0]->GetSize();
  int ret = model_manager_client_->Process(context, hiai_inputs_tensors_, hiai_outputs_tensors_, 3000, iStamp);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "HIAIModelKernel Predict failed by Hiai client using Process function.";
    return lite::RET_ERROR;
  }
  MS_LOG(INFO) << "HIAIModelKernel Predict model success, ret:" << ret << " stamp:" << iStamp;
  return lite::RET_OK;
}

int HIAIModelKernel::ConvertMSTensorToHiaiTensor() {
  MS_LOG(INFO) << "ConvertMSTensorToHiaiTensor ms_input tensor num:" << inputs_.size()
               << " hiai_input tensor num:" << hiai_inputs_tensors_.size();
  if (hiai_inputs_tensors_.size() != inputs_.size()) {
    MS_LOG(ERROR) << "ms_input and hiai_input have different size. ms_input tensor num:" << inputs_.size()
                  << " hiai_input tensor num:" << hiai_outputs_tensors_.size();
    return lite::RET_ERROR;
  }
  for (size_t i = 0; i < hiai_inputs_tensors_.size(); i++) {
    if (hiai_inputs_tensors_.at(i)->GetSize() != inputs_.at(i).DataSize()) {
      MS_LOG(ERROR) << "ms_input and hiai_input have different dataSize. ms_input tensor dataSize "
                    << inputs_.at(i).DataSize() << " hiai_input tensor num:" << hiai_inputs_tensors_.at(i)->GetSize();
      return lite::RET_ERROR;
    }
    auto src_buffer = inputs_.at(i).MutableData();
    if (src_buffer == nullptr) {
      MS_LOG(ERROR) << "For " << model_name_ << ", the ms_input at [" << i << "], tensor name:" << inputs_.at(i).Name()
                    << " buffer is null.";
      return lite::RET_ERROR;
    }
    auto dest_buffer = hiai_inputs_tensors_.at(i)->GetBuffer();
    if (dest_buffer == nullptr) {
      MS_LOG(ERROR) << "For " << model_name_ << ", the hiai_input at [" << i << "], buffer is null.";
      return lite::RET_ERROR;
    }
    MS_LOG(INFO) << "at [" << i << "] hiai_input data size:" << hiai_inputs_tensors_.at(i)->GetSize()
                 << ", buffer:" << dest_buffer << "\n ms_input data size:" << inputs_.at(i).DataSize()
                 << ", buffer:" << src_buffer;
    errno_t err = memcpy_s(dest_buffer, hiai_inputs_tensors_.at(i)->GetSize(), src_buffer, inputs_.at(i).DataSize());
    if (err != lite::RET_OK) {
      MS_LOG(ERROR) << "ms_input memcpy_s to hiai_input failed with error:" << err;
      return lite::RET_ERROR;
    }
  }
  MS_LOG(INFO) << "ConvertMSTensorToHiaiTensor success.";
  return lite::RET_OK;
}

int HIAIModelKernel::ConvertHiaiTensorToMSTensor() {
  MS_LOG(INFO) << "ConvertHiaiTensorToMSTensor ms_output tensor num:" << outputs_.size()
               << " hiai_output tensor num:" << hiai_outputs_tensors_.size();
  if (hiai_outputs_tensors_.size() != outputs_.size()) {
    MS_LOG(ERROR) << "ms_output and hiai_output have different size. ms_output tensor num:" << outputs_.size()
                  << " hiai_output tensor num:" << hiai_outputs_tensors_.size();
    return lite::RET_ERROR;
  }
  for (size_t i = 0; i < hiai_outputs_tensors_.size(); i++) {
    if (hiai_outputs_tensors_.at(i)->GetSize() != outputs_.at(i).DataSize()) {
      MS_LOG(ERROR) << "ms_output and hiai_output have different dataSize. ms_output tensor dataSize "
                    << outputs_.at(i).DataSize()
                    << " hiai_output tensor num:" << hiai_outputs_tensors_.at(i)->GetSize();
      return lite::RET_ERROR;
    }
    auto src_buffer = hiai_outputs_tensors_.at(i)->GetBuffer();
    if (src_buffer == nullptr) {
      MS_LOG(ERROR) << "For " << model_name_ << ", the hiai_output at [" << i << "], buffer is null.";
      return lite::RET_ERROR;
    }
    auto dest_buffer = outputs_.at(i).MutableData();
    if (dest_buffer == nullptr) {
      MS_LOG(ERROR) << "For " << model_name_ << ", the ms_output at [" << i
                    << "], tensor name:" << outputs_.at(i).Name() << " buffer is null.";
      return lite::RET_ERROR;
    }
    MS_LOG(INFO) << "at [" << i << "] hiai_output data size:" << hiai_outputs_tensors_.at(i)->GetSize()
                 << ", buffer:" << src_buffer << " ms_output data size:" << outputs_.at(i).DataSize()
                 << ", buffer:" << dest_buffer;
    errno_t err = memcpy_s(dest_buffer, outputs_.at(i).DataSize(), src_buffer, hiai_outputs_tensors_.at(i)->GetSize());
    if (err != lite::RET_OK) {
      MS_LOG(ERROR) << "hiai_output memcpy_s to ms_output failed with error:" << err;
      return lite::RET_ERROR;
    }
  }
  MS_LOG(INFO) << "ConvertHiaiTensorToMSTensor success.";
  return lite::RET_OK;
}
}  // namespace mindspore