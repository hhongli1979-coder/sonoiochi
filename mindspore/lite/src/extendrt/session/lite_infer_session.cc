/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "runtime/cxx_api/converters.h"
#include "extendrt/session/factory.h"
#include "extendrt/utils/runtime_utils.h"

namespace mindspore {
const size_t tensor_max_size = 0x1000000;

Status LiteInferSession::Init(const std::shared_ptr<Context> context) {
  MS_LOG(INFO) << "SingleOpInferSession::Init";
  return kSuccess;
}

Status LiteInferSession::CompileGraph(FuncGraphPtr graph, const void *data, size_t size) {
  // Lite infer session do not use graph, just use data and size
  MS_LOG(INFO) << "LiteInferSession::CompileGraph";
  MS_EXCEPTION_IF_NULL(data);
  MS_EXCEPTION_IF_ZERO("size", size);
  auto lite_session = CreateLiteSession(ContextUtils::Convert(context_.get()));
  if (lite_session == nullptr) {
    MS_LOG(ERROR) << "Allocate session failed.";
    return kLiteNullptr;
  }

  return kSuccess;
}

Status LiteInferSession::RunGraph() { return kSuccess; }
Status LiteInferSession::RunGraph(const std::vector<tensor::TensorPtr> &inputs,
                                      std::vector<tensor::TensorPtr> *outputs) {
  MS_LOG(INFO) << "SingleOpInferSession::RunGraph with input and outputs";
  return kSuccess;
}
Status LiteInferSession::Resize(const std::vector<tensor::TensorPtr> &inputs,
                                    const std::vector<std::vector<int64_t>> &dims) {
  return kSuccess;
}
std::vector<tensor::TensorPtr> LiteInferSession::GetOutputs() { return outputs_; }
std::vector<tensor::TensorPtr> LiteInferSession::GetInputs() { return inputs_; }
std::vector<std::string> LiteInferSession::GetOutputNames() { return output_names_; }
std::vector<std::string> LiteInferSession::GetInputNames() { return input_names_; }
tensor::TensorPtr LiteInferSession::GetOutputByTensorName(const std::string &tensorName) { return nullptr; }
tensor::TensorPtr LiteInferSession::GetInputByTensorName(const std::string &name) { return nullptr; }

std::shared_ptr<lite::LiteSession> LiteInferSession::CreateLiteSession(lite::InnerContext *context) {
  // auto session = new (std::nothrow) lite::LiteSession();
  auto session = std::make_shared<lite::LiteSession>();
  if (session == nullptr) {
    MS_LOG(ERROR) << "create session failed";
    delete context;
    return nullptr;
  }

  auto ret = session->Init(context);
  if (ret != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "init session failed";
    return nullptr;
  }
  return session;
}

static std::shared_ptr<InferSession> LiteInferSessionCreator(const SessionConfig &config) {
  return std::make_shared<LiteInferSession>(config.context_);
}
REG_SESSION(kLiteInferSession, LiteInferSessionCreator);
}  // namespace mindspore
