/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "tools/converter/quantizer/quant_preprocessor/quant_node_preprocessor.h"
#include "mindspore/core/utils/log_adapter.h"

namespace mindspore::lite {
bool QuantNodePreprocessor::DetermineQuantAll(const mindspore::schema::MetaGraphT &graph,
                                              mindspore::schema::CNodeT *node) {
  if (node->quantType != schema::QuantType_QUANT_NONE) {
    return node->quantType == schema::QuantType_QUANT_ALL;
  }

  UpdateQuantParamsNum(graph, *node);
  if (input_inited_quant_params_ == node->inputIndex.size() &&
      output_inited_quant_params_ == node->outputIndex.size()) {
    node->quantType = schema::QuantType_QUANT_ALL;
    return true;
  }
  return false;
}
void QuantNodePreprocessor::UpdateQuantParamsNum(const schema::MetaGraphT &graph, const schema::CNodeT &node) {
  // update input quant params num
  input_inited_quant_params_ = 0;
  for (auto index : node.inputIndex) {
    auto &input_tensor = graph.allTensors.at(index);
    if (!input_tensor->quantParams.empty()) {
      bool is_quant_params_inited = std::any_of(input_tensor->quantParams.begin(), input_tensor->quantParams.end(),
                                                [](schema::QuantParamT quant_param) { return !quant_param.inited; });

      if (is_quant_params_inited) {
        input_inited_quant_params_++;
      }
    }
  }

  // update output quant params num
  output_inited_quant_params_ = 0;
  for (auto index : node.outputIndex) {
    auto &output_tensor = graph.allTensors.at(index);
    if (!output_tensor->quantParams.empty()) {
      bool is_quant_params_inited = std::any_of(output_tensor->quantParams.begin(), output_tensor->quantParams.end(),
                                                [](schema::QuantParamT quant_param) { return !quant_param.inited; });

      if (is_quant_params_inited) {
        output_inited_quant_params_++;
      }
    }
  }
}

bool QuantNodePreprocessor::DetermineQuantWeight(const schema::MetaGraphT &graph, schema::CNodeT *node) {
  return node->quantType == schema::QuantType_QUANT_WEIGHT;
}

STATUS QuantNodePreprocessor::InferQuantParams(mindspore::schema::MetaGraphT *graph,
                                               const mindspore::schema::CNodeT &node) {
  return RET_OK;
}

QuantPreprocessorRegister *QuantPreprocessorRegister::GetInstance() {
  static QuantPreprocessorRegister instance;
  return &instance;
}

QuantNodePreprocessor *QuantPreprocessorRegister::GetQuantPreprocessor(schema::PrimitiveType op_type) {
  auto it = register_map_.find(op_type);
  if (it != register_map_.end()) {
    return it->second;
  }
  return nullptr;
}
QuantPreprocessorRegister::~QuantPreprocessorRegister() {
  for (const auto &iter : register_map_) {
    delete iter.second;
  }
  this->register_map_.clear();
}

}  // namespace mindspore::lite
