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

#include "device/cpu/arm/graph.h"
#include "utils/log_adapter.h"

using mindspore::kernel::cpu::arm::LiteKernelMod;

namespace mindspore::device::cpu::arm {
Graph::Graph() = default;

Graph::~Graph() = default;

std::vector<LiteKernelMod *> Graph::get_kernels() const {
//  return this->kernels;
}

Graph *Graph::CreateGraph(const char *buf, size_t size) {
  if (buf == nullptr) {
    MS_LOG(ERROR) << "The input buffer is nullptr.";
    return nullptr;
  }

  flatbuffers::Verifier verifier((const uint8_t *)(buf), size);
  if (!lite::VerifyGraphDefBuffer(verifier)) {
    MS_LOG(ERROR) << "The input buffer is not a valid flatbuffer.";
    return nullptr;
  }

  auto graphDef = lite::GetGraphDef(buf);
  auto graph = std::make_unique<Graph>();
  auto ret = graph->Build(graphDef);
  if (0 != ret) {
    MS_LOG(ERROR) << "Build Graph failed.";
    return nullptr;
  }
  return graph.release();
}

int Graph::Build(const lite::GraphDef *graphDef) {
  if (graphDef == nullptr) {
    MS_LOG(ERROR) << "The input graphDef is nullptr.";
    return -1;
  }

  for (size_t i = 0; i < graphDef->subgraphs()->size(); i++) {
    auto *subGraph = SubGraph::CreateSubGraph(graphDef->subgraphs()->GetAs<lite::SubGraphDef>(i));
    if (nullptr == subGraph) {
      MS_LOG(ERROR) << "CreateSubGraph return nullptr";
      return -1;
    }
    this->subGraphs.emplace_back(subGraph);
  }
  return 0;
}

SubGraph::SubGraph() = default;

SubGraph::~SubGraph() = default;

SubGraph *SubGraph::CreateSubGraph(const lite::SubGraphDef *subGraphDef) {
  if (subGraphDef == nullptr) {
    MS_LOG(ERROR) << "The input subGraphDef is nullptr.";
    return nullptr;
  }
  auto subGraph = std::make_unique<SubGraph>();
  auto ret = subGraph->Build(subGraphDef);
  if (0 != ret) {
    MS_LOG(ERROR) << "Build SubGraph failed.";
    return nullptr;
  }
  return subGraph.release();
}

std::vector<LiteKernelMod *> SubGraph::get_kernels() const {
  return this->kernels;
}

int SubGraph::Build(const lite::SubGraphDef *subGraphDef) {
  if (subGraphDef == nullptr) {
    MS_LOG(ERROR) << "The input subGraphDef is nullptr.";
    return -1;
  }
  // tensors
  uint32_t tensorCount = subGraphDef->allTensors()->size();
  for (uint32_t i = 0; i < tensorCount; i++) {
    auto *tensorDef = subGraphDef->allTensors()->GetAs<lite::TensorDef>(i);
    if (tensorDef == nullptr) {
      MS_LOG(ERROR) << i << "th tensorDef in subGraphDef is nullptr";
      return -1;
    }
    std::vector<int> shape;
    if (tensorDef->dims() == nullptr) {
      MS_LOG(DEBUG) << "Dims of " << i << "th tensorDef is nullptr";
    } else {
      if (tensorDef->refCount() == lite::MSCONST_WEIGHT_REFCOUNT) {
        for (size_t j = 0; j < tensorDef->dims()->size(); j++) {
          shape.push_back(tensorDef->dims()->data()[j]);
        }
      }
    }
    auto dataType = tensorDef->dataType();
    auto *tensor = new tensor::Tensor();

  }
  // graph in out
  // node
  uint32_t kernelCount = subGraphDef->nodes()->size();
  for (uint32_t i = 0; i < kernelCount; i++) {
    auto opDef = subGraphDef->nodes()->GetAs<lite::OpDef>(i);
//    auto *liteKernelMod = new LiteKernelMod(nullptr);
//    liteKernelMod->name = opDef->name()->str();
  }

  return 0;
}
}  // namespace mindspore::device::cpu::arm
