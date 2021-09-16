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

#include "train/fusion/mul_add_fusion.h"
#include <vector>
#include "include/errorcode.h"
#include "src/common/log.h"

namespace mindspore {
namespace lite {
STATUS MulAddFusion::DoFusion(schema::MetaGraphT *graph, int mul_index, int bias_index) {
  MS_ASSERT(graph != nullptr);
  auto &mul_node = graph->nodes.at(mul_index);
  auto &bias_node = graph->nodes.at(bias_index);
  auto bias_tensor_index = bias_node->inputIndex.at(1);
  if (mul_node->inputIndex.size() != 2) {
    MS_LOG(DEBUG) << "cat not fusion.";
    return RET_NO_CHANGE;
  }
  mul_node->inputIndex.push_back(bias_tensor_index);
  mul_node->outputIndex = {bias_node->outputIndex};
  graph->nodes.erase(bias_index + graph->nodes.begin());
  auto it = find(graph->subGraph.at(0)->nodeIndices.begin(), graph->subGraph.at(0)->nodeIndices.end(),
                 static_cast<uint32_t>(bias_index));
  if (it == graph->subGraph.at(0)->nodeIndices.end()) {
    MS_LOG(ERROR) << "can not find node in subgraph.";
    return RET_ERROR;
  }
  graph->subGraph.at(0)->nodeIndices.erase(it);
  for (size_t i = 0; i < graph->subGraph.at(0)->nodeIndices.size(); i++) {
    if (graph->subGraph.at(0)->nodeIndices.at(i) > static_cast<uint32_t>(bias_index)) {
      graph->subGraph.at(0)->nodeIndices.at(i)--;
    }
  }
  return RET_OK;
}

STATUS MulAddFusion::Run(schema::MetaGraphT *graph) {
  if (graph == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr";
    return RET_ERROR;
  }
  auto status = SetInOutNode(graph);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "SetInOutNode failed.";
    return RET_ERROR;
  }
  for (size_t i = 0; i < graph->nodes.size(); i++) {
    if (graph->nodes.at(i)->primitive->value.type != schema::PrimitiveType_MatMul) {
      continue;
    }
    if (link_nodes_[i].out_node_idx.size() != 1) {
      continue;
    }
    auto bias_node_index = link_nodes_[i].out_node_idx[0];
    if (graph->nodes.at(bias_node_index)->primitive->value.type != schema::PrimitiveType_BiasAdd) {
      continue;
    }
    status = DoFusion(graph, i, bias_node_index);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "do mul add fusion failed.";
      return RET_ERROR;
    }
  }
  return status;
}
}  // namespace lite
}  // namespace mindspore
