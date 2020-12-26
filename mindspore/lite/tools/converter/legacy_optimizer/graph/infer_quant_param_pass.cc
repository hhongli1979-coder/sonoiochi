/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "tools/converter/legacy_optimizer/graph/infer_quant_param_pass.h"
#include <vector>
#include <memory>
#include "src/common/utils.h"
#include "tools/converter/quantizer/quant_preprocessor/quant_node_preprocessor.h"
#include "tools/common/node_util.h"

namespace mindspore::lite {
STATUS InferQuantParamPass::Run(schema::MetaGraphT *graph) {
  if (graph == nullptr) {
    MS_LOG(ERROR) << "graph is null";
    return RET_NULL_PTR;
  }

  for (auto iter = graph->nodes.begin(); iter != graph->nodes.end(); iter++) {
    auto &node = *iter;
    if (node == nullptr) {
      MS_LOG(ERROR) << "node is null";
      return RET_NULL_PTR;
    }
    auto quant_preprocessor = QuantPreprocessorRegister::GetInstance()->GetQuantPreprocessor(node->primitive->value.type);
    if (quant_preprocessor == nullptr) {
      MS_LOG(WARNING) << "quant preprocessor not found for node: " << node->name;
      continue;
    }

    if (quant_preprocessor->DetermineQuantWeight(*graph, node.get())) {
      continue;
    }

    quant_preprocessor->InferQuantParams(graph, *node);

    quant_preprocessor->DetermineQuantAll(*graph, node.get());
  }
  return RET_OK;
}

bool InferQuantParamPass::DetermineIsWeightQuantNode(schema::CNodeT *cnode) { return true; }

void InferQuantParamPass::DetermineNodeQuantType(const schema::MetaGraphT &graph, schema::CNodeT *cnode) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(cnode != nullptr);
  bool canQuant = true;
  std::vector<uint32_t> input_tensor_indexes;
  if (!IsInt8OpOnlyInput(GetCNodeTType(*cnode))) {
    input_tensor_indexes = cnode->inputIndex;
  } else {
    input_tensor_indexes.push_back(cnode->inputIndex.at(0));
  }
  for (auto &input_tensor_index : input_tensor_indexes) {
    MS_ASSERT(graph.allTensors.size() > inputTensorIdx);
    auto &inTensor = graph.allTensors.at(input_tensor_index);
    MS_ASSERT(inTensor != nullptr);
    if (inTensor->quantParams.empty() || inTensor->quantParams.front() == nullptr ||
        !inTensor->quantParams.front()->inited) {
      canQuant = false;
      break;
    }
  }

  std::vector<uint32_t> output_tensor_indexes;
  if (!IsInt8OpCompare(GetCNodeTType(*cnode))) {
    output_tensor_indexes = cnode->outputIndex;
  }
  for (auto &out_tensor_index : output_tensor_indexes) {
    MS_ASSERT(graph.allTensors.size() > outTensorIdx);
    auto &outTensor = graph.allTensors.at(out_tensor_index);
    MS_ASSERT(outTensor != nullptr);
    if (outTensor->quantParams.empty() || outTensor->quantParams.front() == nullptr ||
        !outTensor->quantParams.front()->inited) {
      canQuant = false;
      break;
    }
  }

  if (canQuant) {
    cnode->quantType = schema::QuantType_AwareTraining;
  } else {
    cnode->quantType = schema::QuantType_QUANT_NONE;
  }
}
}  // namespace mindspore::lite
