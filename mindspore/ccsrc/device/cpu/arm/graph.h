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

#ifndef MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_
#define MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_

#include "kernel/cpu/arm/lite_kernel.h"
#include "device/cpu/arm/context.h"

namespace mindspore::device {
class OrderedKernels {
 public:
  OrderedKernels();
  ~OrderedKernels();
//  static OrderedKernels *CreateFromBuf(const uint8_t *buf, size_t size, Context *context);
  static OrderedKernels *CreateFromSubGraphDef(const lite::SubGraphDef *subGraphDef, Context *context);
  std::vector<kernel::LiteKernelMod *> GetKernels() const;
  std::vector<tensor::Tensor *> &GetInputs() {
    return this->inTensors;
  }
  std::vector<tensor::Tensor *> &GetOutputs() {
    return this->outTensors;
  }

 protected:
  int Build(const lite::SubGraphDef *subGraphDef, Context *context);
  int ConvertTensors(const lite::SubGraphDef *subGraphDef);
  int ConvertKernels(const lite::SubGraphDef *subGraphDef, Context *context);
  int InitGraphInOutTensor(const lite::SubGraphDef *subGraphDef);
  int SortKernels();

 protected:
  std::vector<kernel::LiteKernelMod *> kernels;
  std::vector<tensor::Tensor *> tensors;
  std::vector<tensor::Tensor *> inTensors;
  std::vector<tensor::Tensor *> outTensors;
};

// todo
class Graph {
 public:
  Graph();
  ~Graph();
  static Graph *CreateGraph(const uint8_t *buf, size_t size, Context *context);
  std::vector<device::OrderedKernels *> GetSubgraphs() const;
  std::vector<tensor::Tensor *> &GetInputs() {
    // todo support multi subgraph
    MS_ASSERT(1 <= this->subGraphs.size());
    auto *subGraph = this->subGraphs.front();
    return subGraph->GetInputs();
  }
  std::vector<tensor::Tensor *> &GetOutputs() {
    // todo support multi subgraph
    MS_ASSERT(1 <= this->subGraphs.size());
    auto *subGraph = this->subGraphs.front();
    return subGraph->GetOutputs();
  }

 protected:
  int Build(const lite::GraphDef *graphDef, Context *context);

 protected:
  std::string graphName;
  std::vector<OrderedKernels *> subGraphs;

};
}  // namespace mindspore::device

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_
