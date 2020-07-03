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


#include "cinclude/ms_collection.h"
#include <schema_c/inner/op_generated.h>
#include "csrc/operator/npu/npu_quant_pass.h"

namespace mindspore {
namespace predict_c {
int NPUQuantPass::Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) {
  if (subGraphDef == nullptr || graph == nullptr) {
    MS_LOGE("param is null");
    return RET_ERROR;
  }

  uint32_t opCount = subGraphDef->nodes()->size();
  for (uint32_t i = 0; i < opCount; i++) {
    auto nodeDef = subGraphDef->nodes()->GetAs<OpDef>(i);
    auto nodeId = String(nodeDef->name()->c_str());
    auto node = graph->GetNode(nodeId);
    if (node == nullptr) {
      continue;
    }
    if (node->Type() != "QuantDTypeCast") {
      continue;
    }
    MS_ASSERT(node->GetInputTensors().size() == 1);
    MS_ASSERT(node->GetOutputTensors().size() == 1);
    auto inputTesnor = node->GetInputTensors()[0];
    auto outputTesnor = node->GetOutputTensors()[0];
    if (node->GetAllOutEdges().size() > 0) {
      MS_ASSERT(node->GetAllOutEdges().size() == 1);
      auto outNode = (*node->GetAllOutEdges().begin());
      outNode->ReplaceInputTensor(outputTesnor, inputTesnor);
      inputTesnor->SetDataType(DataType_DT_FLOAT);
      if (node->GetAllInEdges().size() == 1) {
        auto inNode = *(node->GetAllInEdges().begin());
        outNode->ReplaceInEdge(node, inNode);
        inNode->ReplaceOutEdge(node, outNode);
      } else {
        outNode->ReplaceInEdge(node, nullptr);
      }
    } else {
      MS_ASSERT(node->GetAllInEdges().size() == 1);
      auto inNode = (*node->GetAllInEdges().begin());
      inNode->ReplaceOutputTensor(inputTesnor, outputTesnor);
      outputTesnor->SetDataType(DataType_DT_FLOAT);
      inNode->ReplaceOutEdge(node, nullptr);
    }
    graph->DeleteNodes({node});
  }
  MS_LOGI("run NPUQuantPass pass succ");
  return RET_OK;
}

}  // namespace predict_c
}  // namespace mindspore
