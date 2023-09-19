/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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
#include <functional>
#include <string>
#include <vector>

#include "src/extendrt/session/lite_infer_session.h"

#include "extendrt/mock/lite_runtime/converters.h"
#include "extendrt/session/factory.h"
#include "extendrt/utils/runtime_utils.h"
#include "extendrt/utils/tensor_utils.h"

namespace mindspore {
namespace {
std::mutex g_build_graph_mutex;
}

Status LiteInferSession::Init(const std::shared_ptr<Context> &context, const ConfigInfos &config_info) {
  MS_LOG(INFO) << "LiteInferSession::Init";
  context_ = context;
  lite_session_ = CreateLiteSession(ContextUtils::Convert(context_.get()));
  MS_EXCEPTION_IF_NULL(lite_session_);
  return kSuccess;
}

Status LiteInferSession::CompileGraph(FuncGraphPtr graph, const void *data, size_t size, uint32_t *) {
  MS_LOG(INFO) << "LiteInferSession::CompileGraph";
  // This lock can be removed when LiteRT supports concurrent multithreading compilation.
  std::lock_guard<std::mutex> lock(g_build_graph_mutex);
  // Lite infer session do not use graph, just use data and size
  MS_EXCEPTION_IF_NULL(data);
  MS_EXCEPTION_IF_ZERO("size", size);
  lite_session_ = CreateLiteSession(ContextUtils::Convert(context_.get()));
  MS_EXCEPTION_IF_NULL(lite_session_);

  auto ret = lite_session_->LoadModelAndCompileByBuf(static_cast<const char *>(data), kMindIR, size);
  if (ret != RET_OK) {
    MS_LOG(EXCEPTION) << "load model and compile failed";
  }

  return kSuccess;
}

void LiteInferSession::ResetTensorData(std::vector<void *> old_data, const std::vector<lite::Tensor *> &tensors) {
  for (size_t j = 0; j < old_data.size(); j++) {
    tensors.at(j)->set_data(old_data.at(j));
  }
}

std::vector<MSTensor> LiteInferSession::GetLiteSessionOutputs() {
  std::vector<MSTensor> empty;
  if (lite_session_ == nullptr) {
    MS_LOG(ERROR) << "Session is null.";
    return empty;
  }
  std::vector<MSTensor> res;
  auto names = lite_session_->GetOutputTensorNames();
  if (names.empty()) {
    MS_LOG(ERROR) << "The output tensor name of this model is null.";
    return empty;
  }
  auto outputs = lite_session_->GetOutputs();
  if (outputs.empty()) {
    MS_LOG(ERROR) << "The outputs of model is null.";
    return empty;
  }
  if (names.size() != outputs.size()) {
    MS_LOG(ERROR) << "The size of outputs dose not match the size of names.";
    return empty;
  }
  res.resize(names.size());
  for (size_t i = 0; i < names.size(); i++) {
    auto impl = std::make_shared<LiteTensorImpl>(outputs[names[i]]);
    if (impl == nullptr || impl->lite_tensor() == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return empty;
    }
    auto tensor = MSTensor(impl);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor failed.";
      return empty;
    }
    res[i] = tensor;
  }
  return res;
}

Status LiteInferSession::RunGraph(uint32_t, const std::vector<tensor::Tensor> &inputs,
                                  std::vector<tensor::Tensor> *outputs) {
  MS_LOG(INFO) << "SingleOpInferSession::RunGraph with input and outputs";
  MS_EXCEPTION_IF_NULL(outputs);
  MS_EXCEPTION_IF_NULL(lite_session_);

  auto input_tensors = lite_session_->GetInputs();
  auto ret = TensorUtils::SyncTensorsToLiteTensors(inputs, &input_tensors);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "DefaultInferSession::RunGraph Copy Data Pointer to input tensors failed";
    return kLiteError;
  }
  ret = lite_session_->RunGraph();
  // todo need?  ResetTensorData(old_data, input_tensors);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Run graph failed.";
    return kLiteError;
  }
  MS_LOG(DEBUG) << "Run graph success.";
  auto res = GetLiteSessionOutputs();
  if (res.empty()) {
    MS_LOG(DEBUG) << "Empty outputs.";
    return kLiteError;
  }
  outputs->clear();
  *outputs = TensorUtils::MSTensorToTensor(res);
  return kSuccess;
}

std::vector<MutableTensorImplPtr> LiteInferSession::GetOutputs(uint32_t) {
  auto outputs = lite_session_->GetOutputs();
  std::vector<MutableTensorImplPtr> output_tensors;
  for (auto &iter : outputs) {
    auto output = iter.second;
    auto impl = std::make_shared<LiteTensorImpl>(output);
    output_tensors.emplace_back(impl);
  }
  return output_tensors;
}

std::vector<MutableTensorImplPtr> LiteInferSession::GetInputs(uint32_t) {
  auto inputs = lite_session_->GetInputs();
  std::vector<MutableTensorImplPtr> input_tensors;
  for (auto &input : inputs) {
    auto impl = std::make_shared<LiteTensorImpl>(input);
    input_tensors.emplace_back(impl);
  }
  return input_tensors;
}

std::vector<std::string> LiteInferSession::GetOutputNames(uint32_t) {
  auto outputs = lite_session_->GetOutputs();
  std::vector<std::string> output_names;
  std::transform(outputs.begin(), outputs.end(), std::back_inserter(output_names),
                 [](auto iter) { return iter.first; });
  return output_names;
}

std::vector<std::string> LiteInferSession::GetInputNames(uint32_t) {
  return ConvertToTensorNames(lite_session_->GetInputs());
}
MutableTensorImplPtr LiteInferSession::GetOutputByTensorName(uint32_t graph_id, const std::string &name) {
  auto outputs = lite_session_->GetOutputs();
  for (auto &iter : outputs) {
    auto output = iter.second;
    if (output->tensor_name() == name) {
      return std::make_shared<LiteTensorImpl>(output);
    }
  }
  return nullptr;
}

MutableTensorImplPtr LiteInferSession::GetInputByTensorName(uint32_t graph_id, const std::string &name) {
  auto inputs = lite_session_->GetInputs();
  for (auto &input : inputs) {
    if (input->tensor_name() == name) {
      return std::make_shared<LiteTensorImpl>(input);
    }
  }
  return nullptr;
}

std::shared_ptr<lite::LiteSession> LiteInferSession::CreateLiteSession(
  const std::shared_ptr<lite::InnerContext> &context) {
  auto session = std::make_shared<lite::LiteSession>();
  if (session == nullptr) {
    MS_LOG(ERROR) << "create session failed";
    return nullptr;
  }

  auto ret = session->Init(context);
  if (ret != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "init session failed";
    return nullptr;
  }
  return session;
}

std::vector<std::string> LiteInferSession::ConvertToTensorNames(
  const std::vector<mindspore::lite::Tensor *> &lite_tensors) {
  std::vector<std::string> tensor_names;
  std::transform(lite_tensors.begin(), lite_tensors.end(), std::back_inserter(tensor_names),
                 [](mindspore::lite::Tensor *lite_tensor) {
                   MS_EXCEPTION_IF_NULL(lite_tensor);
                   return lite_tensor->tensor_name();
                 });
  return tensor_names;
}

static std::shared_ptr<InferSession> LiteInferSessionCreator(const std::shared_ptr<Context> &ctx,
                                                             const ConfigInfos &config_infos) {
  auto session = std::make_shared<LiteInferSession>();
  auto ret = session->Init(ctx, config_infos);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Init session failed.";
    return nullptr;
  }
  return session;
}
REG_SESSION(kLiteInferSession, LiteInferSessionCreator);
}  // namespace mindspore
