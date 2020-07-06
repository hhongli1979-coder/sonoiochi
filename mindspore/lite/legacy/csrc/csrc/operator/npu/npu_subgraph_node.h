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

#ifndef PREDICT_SRC_NPU_SUBGRAPH_H_
#define PREDICT_SRC_NPU_SUBGRAPH_H_

#include "csrc/graph.h"
#include "csrc/node.h"
#include <cmath>
#include <unordered_map>
#include "cinclude/ms_collection.h"
#ifdef USE_HIAI_DDK
#include "HiAiModelManagerService.h"
#endif
#include "operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
class NPUGraphNode : public Node {
 public:
  // TODO: ~NPUGraphNode
  explicit NPUGraphNode(const NODE_ID &id) : Node(id + "_npu_graph"){};
  ~NPUGraphNode() override;
  int Build(SubGraph *graph, const Vector<Node *> &npuNodes, const InnerContext *ctx);
  int Run(const InnerContext *ctx) override;
  int RunWithCallback(const TensorCallBack &before, const TensorCallBack &after, const InnerContext *ctx) override;
  int InferShape() override;
  int ReSize() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);

  bool IsNPUGraphNode(Node *node);
  bool IsInputTensor(Tensor *tensor);
  bool IsOutputTensor(Tensor *tensor);

  bool IsModelInputNode(Node *node);
  bool IsModelOutputNode(Node *node);
  void AddOutputNodes(Node *node);
  void AddInputNodes(Node *node);
  Vector<ge::Operator> GetInputGeNodes();
  Vector<ge::Operator> GetOutputGeNodes();
  String GetModelName();
#ifdef USE_HIAI_DDK
  void SetClientSync(Unique_ptr<hiai::AiModelMngerClient> client);
  Unique_ptr<hiai::AiModelMngerClient> GetHiaiModelManagerClient();
  void SetInputDims(Vector<hiai::TensorDimension> &inputDims);
  void SetOutputDims(Vector<hiai::TensorDimension> &outputDimsIn);
#endif
  int BuildNpuOPInput();
  SubGraph *RootGraph() { return rootGraph_; }

 private:
  void set_graph(SubGraph *rootGraph, const Vector<Node *> &graph) {
    graph_ = graph;
    rootGraph_ = rootGraph;
  }
  void BuildInputOutEdges();

  void BuildInputOutTensor();

  Vector<ge::Operator> GetGeNodes(const Vector<Node *> &nodes);

 protected:
  Vector<Node *> graph_;
  Vector<Node *> inputNodes_;
  Vector<Node *> outputNodes_;
  SubGraph *rootGraph_;
  Vector<ge::Operator> inputGeNodes_;
  String modelName;
#ifdef USE_HIAI_DDK
  hiai::AiContext modelCtx_;
  Unique_ptr<hiai::AiModelMngerClient> clientSync_{nullptr};
  Vector<hiai::TensorDimension> inputDims;
  Vector<hiai::TensorDimension> outputDims;
  Vector<Unique_ptr<hiai::AiTensor>> deviceInputTensors;
  Vector<Unique_ptr<hiai::AiTensor>> deviceCopyInputTensors;
  Vector<Unique_ptr<hiai::AiTensor>> deviceOutputTensors;
#endif
  Unique_ptr<OpBase> prePostOp_{nullptr};
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_NPU_SUBGRAPH_H_
