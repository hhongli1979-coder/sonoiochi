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
#include "mindspore/lite/include/api/cell.h"
#include "mindspore/lite/include/api/context.h"
#include "src/common/log_adapter.h"

namespace mindspore::api {

class GraphImpl {};

std::vector<Output> CellBase::operator()(const std::vector<Input> &inputs) const { return Clone()->Construct(inputs); }

ParameterCell::ParameterCell(const ParameterCell &cell) : tensor_(cell.tensor_.Clone()) {}
ParameterCell &ParameterCell::operator=(const ParameterCell &cell) {
  if (&cell == this) {
    return *this;
  }
  tensor_ = cell.tensor_.Clone();
  return *this;
}

ParameterCell::ParameterCell(ParameterCell &&cell) : tensor_(cell.tensor_) {}

ParameterCell &ParameterCell::operator=(ParameterCell &&cell) {
  if (&cell == this) {
    return *this;
  }
  tensor_ = cell.tensor_;
  return *this;
}

ParameterCell::ParameterCell(const Tensor &tensor) : tensor_(tensor.Clone()) {}

ParameterCell &ParameterCell::operator=(const Tensor &tensor) {
  tensor_ = tensor.Clone();
  return *this;
}

ParameterCell::ParameterCell(Tensor &&tensor) : tensor_(tensor) {}

ParameterCell &ParameterCell::operator=(Tensor &&tensor) {
  tensor_ = tensor;
  return *this;
}

GraphCell::GraphCell(const Graph &graph) : graph_(std::make_shared<Graph>(graph)) {
  if (graph_ == nullptr) {
    MS_LOG(ERROR) << "Invalid graph.";
    is_valid_ = false;
  }
}

GraphCell::GraphCell(const std::shared_ptr<Graph> &graph) : graph_(graph) {
  if (graph_ == nullptr) {
    MS_LOG(ERROR) << "Invalid graph.";
    is_valid_ = false;
  }
}

GraphCell::GraphCell(Graph &&graph) : graph_(std::make_shared<Graph>(graph)) {
  if (graph_ == nullptr) {
    MS_LOG(ERROR) << "Invalid graph.";
    is_valid_ = false;
  }
}

Status GraphCell::Run(const std::vector<Buffer> &inputs, std::vector<Buffer> *outputs) const {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status GraphCell::Load() {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status GraphCell::GetInputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                                std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) const {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

Status GraphCell::GetOutputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                                 std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) const {
  MS_LOG(ERROR) << "Unsupported feature.";
  return FAILED;
}

InputAndOutput::InputAndOutput() : cell_(nullptr), prev_(), index_(-1) {}

InputAndOutput::InputAndOutput(const Tensor &tensor)
    : cell_(std::make_shared<ParameterCell>(tensor.Clone())), prev_(), index_(-1) {}
InputAndOutput::InputAndOutput(Tensor &&tensor) : cell_(std::make_shared<ParameterCell>(tensor)), prev_(), index_(-1) {}

InputAndOutput::InputAndOutput(const std::shared_ptr<CellBase> &cell, const std::vector<InputAndOutput> &prev,
                               int32_t index)
    : cell_(cell), prev_(prev), index_(index) {}

}  // namespace mindspore::api
