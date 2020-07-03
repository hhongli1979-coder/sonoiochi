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

#include "csrc/graph_execution.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
GraphExecution::GraphExecution(const InnerContext *ctx) : graph(nullptr), _ctx(ctx) {}

GraphExecution::GraphExecution(Graph *staticGraph, const InnerContext *ctx) : _ctx(ctx) {
  graph = staticGraph;
  if (graph != nullptr) {
    outputTensors = graph->GetOutputs();
  }
}

GraphExecution::~GraphExecution() {}


int GraphExecution::Run(const Vector<Tensor *> &inputs, const TensorCallBack &before,
                        const TensorCallBack &after) {

  for(size_t i = 0; i < graph->Subgraphs()->size(); i++){
    SubGraph* sub = (*graph->Subgraphs())[i];
    const Vector<Node*>& nodes = sub->Nodes();
    for(size_t index = 0; index < nodes.size(); index++){
      if(before || after){
        nodes[index]->RunWithCallback(before, after, _ctx);
      }else{
        nodes[index]->Run(_ctx);
      }

    }
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
