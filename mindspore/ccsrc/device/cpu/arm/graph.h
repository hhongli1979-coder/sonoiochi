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

namespace mindspore::device::cpu::arm {
class SubGraph {
 public:
  SubGraph();
  ~SubGraph();
  static SubGraph *CreateSubGraph(const lite::SubGraphDef *subGraphDef, Context *context);
  std::vector<kernel::cpu::arm::LiteKernelMod *> GetKernels() const;

 protected:
  int Build(const lite::SubGraphDef *subGraphDef, Context *context);
  int ConvertTensors(const lite::SubGraphDef *subGraphDef);
  int ConvertKernels(const lite::SubGraphDef *subGraphDef, Context *context);
  int InitGraphInOutTensor(const lite::SubGraphDef *subGraphDef);
  int SortKernels();

 protected:
  std::vector<kernel::cpu::arm::LiteKernelMod *> kernels;
  std::vector<tensor::Tensor *> tensors;
  std::vector<tensor::Tensor *> packedTensors;
  std::vector<const tensor::Tensor *> graphInTensors;
  std::vector<const tensor::Tensor *> graphOutTensors;
};

class Graph {
 public:
  Graph();
  ~Graph();
  std::vector<device::cpu::arm::SubGraph *> GetSubgraphs() const;
  static Graph *CreateGraph(const uint8_t *buf, size_t size, Context *context);

 protected:
  int Build(const lite::GraphDef *graphDef, Context *context);

 protected:
  std::string graphName;
  std::vector<SubGraph *> subGraphs;

};
}  // namespace mindspore::device::cpu::arm

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_
