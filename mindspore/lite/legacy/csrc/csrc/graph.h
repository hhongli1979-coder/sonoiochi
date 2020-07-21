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

#ifndef PREDICT_SRC_GRAPH_H_
#define PREDICT_SRC_GRAPH_H_

#include "cinclude/tensor.h"
#include "csrc/node.h"
#ifdef USE_HIAI_DDK
#include "HiAiModelManagerService.h"
#endif
namespace mindspore {
namespace predict_c {

class SubGraph {
 public:
  SubGraph();
  virtual ~SubGraph();
  static SubGraph *CreateSubGraph(const SubGraphDef *subGraphDef, const InnerContext *ctx);
  int Build(const SubGraphDef *subGraphDef, const InnerContext *ctx);
  bool IsInputTensor(Tensor *tensor);
  bool IsOutputTensor(Tensor *tensor);

  SubGraph(SubGraph *parentGraph, Vector<Node *> subNodes, OP_ARCH arch);

  Vector<Node *> TopologicalSort();

  const Vector<Node *>& Nodes() const{
    return nodes;
  }

  Node *HorizontalFusionNode(Node *node1, Node *node2);

  int Resize(const Vector<Tensor*>& resizedIn);

  int ResetInput(Vector<Tensor*>& input);

  bool IsInputIndex(uint32_t i);
  bool IsOutputIndex(uint32_t i);

  const Vector<uint32_t> *GetInputIndices() const;
  const Vector<uint32_t> *GetOutputIndices() const;

  Vector<Tensor *>& GetInputs();
  Vector<Tensor *>& GetOutputs();
  Vector<Pair<String, Vector<Tensor *>>> MoveOutputsMap();
  void FreeAllTensors();

  void AddSubgraph(SubGraph *g) { subgraphs.push_back(g); }
  inline const String& GraphName() const { return graphName_; }
#ifdef USE_HIAI_DDK
  void set_hiaiModelManagerClient(Unique_ptr<hiai::AiModelMngerClient> client) {
    hiaiModelManagerClients.push_back(client);
  }
  int RebuildNPUIR();
#endif
 private:
  int ConvertIndex(const flatbuffers::Vector<uint32_t> *srcIndex, Vector<uint32_t> *dstIndex);

  int ConvertAllTensor(const flatbuffers::Vector<flatbuffers::Offset<TensorDef>> *srcTensors);

 protected:
  String graphName_;
  Vector<uint32_t> inputIndices;
  Vector<uint32_t> outputIndices;
  Vector<Tensor*> inputs;
  Vector<Tensor*> outputs;
  Vector<Tensor *> allTensors;  // weight + input + output
  Vector<SubGraph *> subgraphs;
  Vector<Node*> nodes;
#ifdef USE_HIAI_DDK
  Vector<Unique_ptr<hiai::AiModelMngerClient>> hiaiModelManagerClients;
#endif
};

class Graph {
 public:
  Graph();
  ~Graph();
  static Graph *CreateFromBuf(const char *buf, size_t size, const InnerContext *ctx);

  Vector<Tensor *> GetInputs();
  Vector<Tensor *> GetOutputs();

  Vector<Pair<String, Vector<Tensor *>>> MoveOutputsMap();

  void FreeAllTensors();

  int Build(const GraphDef *def, const InnerContext *ctx);

  int RunPass(const GraphDef *def, const InnerContext *ctx);

  void RebuildDepends();

  int Resize(const Vector<Tensor*>& resizedIn);

  Vector<SubGraph *> *Subgraphs();

 protected:
  friend class GraphExecution;

  Vector<SubGraph *> subgraphs;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_GRAPH_H_
