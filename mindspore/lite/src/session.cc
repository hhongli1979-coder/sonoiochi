/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <sstream>
#include "src/session.h"
#include "utils/base_ref.h"
#include "src/fb_to_anf/minnie_build_graph.h"
#include "operator/ops.h"
#include "session/session_factory.h"
#include "mindspore/lite/src/train/train_session.h"
namespace mindspore::inference {
int Session::Init(const std::string &device, uint32_t device_id) {
  MS_LOG(ERROR) << "TODO InitSession for device, return nullptr";
  return 0;
}

Session::Session(std::shared_ptr<session::SessionBasic> session_basic) {
  this->session_impl_ = session_basic;
}

uint32_t Session::CompileGraph(const FuncGraphPtr funcGraphPtr) {
  return session_impl_->CompileGraph(NOT_NULL(funcGraphPtr));
}

MultiTensor Session::RunGraph(uint32_t graph_id, const std::vector<std::shared_ptr<inference::MSTensor>> &inputs) {
  std::vector<tensor::TensorPtr> inTensors;
  inTensors.resize(inputs.size());
  bool has_error = false;
  std::transform(inputs.begin(), inputs.end(), inTensors.begin(),
                 [&has_error](const std::shared_ptr<inference::MSTensor> &tensor_ptr) -> tensor::TensorPtr {
                     if (tensor_ptr == nullptr) {
                       MS_LOG(WARNING) << "input MSTensor is nullptr, return nullptr";
                       has_error = true;
                       return nullptr;
                     }
                     auto tensor = static_cast<inference::Tensor *>(tensor_ptr.get());
                     if (tensor == nullptr) {
                       MS_LOG(ERROR) << "Can not cast input MSTensor to tensor";
                       has_error = true;
                       return nullptr;
                     }
                     return tensor->tensor();
                 });
  if (has_error) {
    MS_LOG(ERROR) << "Init Tensor failed, returning empty result";
    std::vector<std::vector<std::shared_ptr<inference::MSTensor>>> multiTensor;
    return multiTensor;
  }
  std::vector<tensor::TensorPtr> outputs;
  session::TrainSession *train_session = dynamic_cast<session::TrainSession *>(session_impl_.get());
  train_session->RunGraph(graph_id, inTensors, &outputs);

  std::vector<std::vector<std::shared_ptr<inference::MSTensor>>> ret;
  std::vector<std::shared_ptr<inference::MSTensor>> singleRet;
  for (const auto &output : outputs) {
    auto msTensor = std::shared_ptr<inference::MSTensor>(MSTensor::CreateTensor(output->data_type(), output->shape()));
    auto *dstData = msTensor->MutableData();
    auto *srcData = output->Data();
    memcpy(dstData, srcData, msTensor->Size());
    singleRet.emplace_back(msTensor);
  }
  ret.emplace_back(singleRet);
  return ret;
}

FuncGraphPtr LoadModel(const char *model_buf, size_t size, const std::string &device) {
  return lite::RunBuildAnfGraph(model_buf, size);
}

std::shared_ptr<MSSession> MSSession::CreateSession(const std::string &device, uint32_t device_id) {
  auto trainSession = session::SessionFactory::Get().Create(device);
  //nullptr
  auto session = std::make_shared<mindspore::inference::Session>(trainSession);
  return session;
}
}  // namespace mindspore::inference
