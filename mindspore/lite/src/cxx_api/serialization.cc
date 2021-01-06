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

#include "mindspore/lite/include/api/serialization.h"
#include <algorithm>
#include <queue>
#include <set>
#include "mindspore/lite/include/api/graph.h"
#include "src/cxx_api/graph/graph_data.h"
#include "mindspore/lite/include/api/types.h"
#include "src/lite_model.h"
#include "src/common/log_adapter.h"

namespace mindspore::api {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

Graph Serialization::LoadModelFromBuffer(const char *model_buf, size_t size, enum ModelType) {
  static Graph empty = Graph(nullptr);
  empty.is_valid_ = false;
  if (model_buf == nullptr) {
    MS_LOG(ERROR) << "Model buf is nullptr.";
    return empty;
  }
  if (size == 0) {
    MS_LOG(ERROR) << "Buf size is 0.";
    return empty;
  }
  auto model = std::shared_ptr<lite::LiteModel>(new (std::nothrow) lite::LiteModel(), [](auto p) {
    free(p->buf);
    delete p;
  });
  if (model == nullptr) {
    MS_LOG(ERROR) << "New model failed.";
    return empty;
  }
  model->buf = reinterpret_cast<char *>(malloc(size));
  if (model->buf == nullptr) {
    MS_LOG(ERROR) << "New inner model buf failed.";
    return empty;
  }
  memcpy(model->buf, model_buf, size);
  model->buf_size_ = size;
  auto status = model->ConstructModel();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Construct model failed.";
    return empty;
  }
  Graph graph = Graph(std::make_shared<Graph::GraphData>(model));
  return graph;
}

Graph Serialization::LoadModel(const std::string &file, ModelType model_type) {
  static Graph empty = Graph(nullptr);
  empty.is_valid_ = false;
  MS_LOG(ERROR) << "Unsupported Feature.";
  return empty;
}

Status Serialization::LoadCheckPoint(const std::string &ckpt_file, std::map<std::string, Buffer> *parameters) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Serialization::SetParameters(const std::map<std::string, Buffer> &parameters, Model *model) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Serialization::ExportModel(const Model &model, ModelType model_type, Buffer *model_data) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status Serialization::ExportModel(const Model &model, ModelType model_type, const std::string &model_file) {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}
}  // namespace mindspore::api
