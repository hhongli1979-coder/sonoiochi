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
#include "mindspore/lite/include/api/model.h"
#include "mindspore/lite/include/api/context.h"
#include "src/cxx_api/model/model_impl.h"
#include "src/common/log_adapter.h"

namespace mindspore::api {
Status Model::Build(const std::map<std::string, std::string> &options) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Model::Build(const std::map<std::string, std::string> &options, const Context &context) {
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "Model implement is null.";
    return FAILED;
  }
  return impl_->Build(options, context);
}

Status Model::Train(const DataSet &dataset, bool data_sink, std::map<std::string, Buffer> *outputs) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Model::Eval(const DataSet &dataset, bool data_sink, std::map<std::string, Buffer> *outputs) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Model::Predict(const std::vector<Buffer> &inputs, std::vector<Buffer> *outputs) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Model::Predict() {
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "Model implement is null.";
    return FAILED;
  }
  return impl_->Predict();
}

Status Model::GetInputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                            std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) const {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Model::GetOutputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                             std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) const {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Model::Model(const GraphCell &graph_cell) {
  if (impl_ != nullptr) {
    if (graph_cell.GetGraph() != nullptr) {
      impl_->SetGraphCell(std::make_shared<GraphCell>(graph_cell));
    }
  } else {
    MS_LOG(ERROR) << "Create session failed.";
    is_valid_ = false;
  }
}

Model::Model(const std::vector<Output> &network) {
  MS_LOG(INFO) << "Unsupported feature.";
  is_valid_ = false;
}

Model::~Model() {}

bool Model::CheckModelSupport(const std::string &device_type, ModelType) {
  MS_LOG(INFO) << "Unsupported feature.";
  return false;
}

}  // namespace mindspore::api
