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

#include "src/cxx_api/model/model_impl.h"
#include <memory>
#include <unordered_map>
#include "mindspore/lite/include/api/context.h"
#include "mindspore/lite/include/lite_session.h"
#include "src/lite_session.h"
#include "src/lite_model.h"
#include "src/cxx_api/graph/graph_data.h"
#include "src/cxx_api/context/context_impl.h"
#include "src/common/log_adapter.h"

namespace mindspore::api {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

Status ModelImpl::Build(const std::map<std::string, std::string> &, const Context &context) {
  MS_LOG(INFO) << "Start build model.";
  if (graph_cell_ == nullptr) {
    MS_LOG(ERROR) << "Graph cell is null.";
    return FAILED;
  }

  auto model = graph_cell_->GetGraph()->graph_data_->GetLiteModel();
  if (model == nullptr) {
    MS_LOG(ERROR) << "Lite model is null.";
    return FAILED;
  }

  auto lite_context = context.impl_->GetLiteContext();
  auto ret = session_->Init(lite_context.get());
  // save result
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build model failed.";
    return FAILED;
  }
  ret = session_->CompileGraph(model.get());
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build model failed.";
    return FAILED;
  }
  MS_LOG(INFO) << "Build model success.";
  return SUCCESS;
}

Status ModelImpl::Predict() const {
  auto ret = session_->RunGraph();
  if (ret != SUCCESS) {
    MS_LOG(ERROR) << "Run graph failed.";
    return FAILED;
  }
  MS_LOG(INFO) << "Run graph success.";
  return SUCCESS;
}

Status ModelImpl::GetInputsByTensorName(const std::string &tensor_name, mindspore::tensor::MSTensor **inputs) const {
  *inputs = session_->GetInputsByTensorName(tensor_name);
  return SUCCESS;
}

Status ModelImpl::GetOutputTensorNames(std::vector<std::string> *tensor_names) const {
  *tensor_names = session_->GetOutputTensorNames();
  return SUCCESS;
}

Status ModelImpl::GetOutputByTensorName(const std::string &tensor_name, mindspore::tensor::MSTensor **output) const {
  *output = session_->GetOutputByTensorName(tensor_name);
  return SUCCESS;
}

Status ModelImpl::GetOutputs(std::unordered_map<std::string, mindspore::tensor::MSTensor *> *outputs) const {
  *outputs = session_->GetOutputs();
  return SUCCESS;
}

Status ModelImpl::Resize(const std::vector<mindspore::tensor::MSTensor *> &inputs,
                         const std::vector<std::vector<int>> &dims) const {
  session_->Resize(inputs, dims);
  return SUCCESS;
}

}  // namespace mindspore::api
