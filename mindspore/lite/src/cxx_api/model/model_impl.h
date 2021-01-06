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
#ifndef MINDSPORE_LITE_SRC_CXX_API_MODEL_MODEL_IMPL_H
#define MINDSPORE_LITE_SRC_CXX_API_MODEL_MODEL_IMPL_H
#include <functional>
#include <map>
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <unordered_map>
#include "mindspore/lite/include/api/context.h"
#include "mindspore/lite/include/api/model.h"
#include "mindspore/lite/include/api/cell.h"
#include "src/lite_session.h"

namespace mindspore::api {
class ModelImpl {
 public:
  ModelImpl() {}
  ~ModelImpl() = default;

  Status Build(const std::map<std::string, std::string> &options, const Context &context);
  Status Predict() const;

  Status GetInputsByTensorName(const std::string &tensor_name, mindspore::tensor::MSTensor **inputs) const;
  Status GetOutputTensorNames(std::vector<std::string> *tensor_names) const;
  Status GetOutputByTensorName(const std::string &tensor_name, mindspore::tensor::MSTensor **output) const;
  Status GetOutputs(std::unordered_map<std::string, mindspore::tensor::MSTensor *> *outputs) const;
  Status Resize(const std::vector<mindspore::tensor::MSTensor *> &inputs,
                const std::vector<std::vector<int>> &dims) const;

 private:
  friend class Model;
  std::shared_ptr<GraphCell> graph_cell_;
  std::shared_ptr<lite::LiteSession> session_;
  void SetGraphCell(const std::shared_ptr<GraphCell> &graph_cell) { graph_cell_ = graph_cell; }
};
}  // namespace mindspore::api

#endif  // MINDSPORE_LITE_SRC_CXX_API_MODEL_MODEL_IMPL_H
