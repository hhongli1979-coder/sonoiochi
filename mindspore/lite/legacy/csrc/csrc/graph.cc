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

#include "csrc/graph.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#include "csrc/graph_execution.h"
#include "csrc/pass.h"
#include "csrc/fusion_transpose_pass.h"
#include "operator/npu/npu_pass.h"
#include "csrc/graph.h"
#ifdef MS_COMPILE_IOS
#include <utility>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <memory>
#include "csrc/op_registry.h"
#endif
#ifdef SUPPORT_NPU
#include "operator/npu/npu_model_manager.h"
#endif
namespace mindspore {
namespace predict_c {
static const uint32_t G_MAX_OP_COUNT = 10000;

Graph *Graph::CreateFromBuf(const char *buf, size_t size, const InnerContext *ctx) {
  if (buf == nullptr) {
    MS_LOGE("the input buffer is nullptr");
    return nullptr;
  }

  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (!VerifyGraphDefBuffer(verify)) {
    MS_LOGE("the buffer is invalid and fail to create graph");
    return nullptr;
  }

  auto graphDef = GetGraphDef(buf);

  Graph* graph = new Graph();
  if (graph == nullptr) {
    MS_LOGE("graph malloc fail");
    return nullptr;
  }
  auto ret = graph->Build(graphDef, ctx);
  if (ret != RET_OK) {
    MS_LOGE("build graph fail");
    return nullptr;
  }
  ret = graph->RunPass(graphDef, ctx);
  if (ret != RET_OK) {
    MS_LOGE("run pass fail");
    return nullptr;
  }
  return graph;
}

int Graph::RunPass(const GraphDef *graphDef, const InnerContext *ctx) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return RET_OK;
  }

  PassManager passManager;
  int ret;

#ifdef SUPPORT_NPU
  ret = AddNPUPass(passManager);
  if (ret != RET_OK) {
    MS_LOGE("addNPUPass failed");
    return ret;
  }
#endif

  for (size_t i = 0; i < graphDef->subgraphs()->size(); i++) {
    ret = passManager.Run(subgraphs[i], graphDef->subgraphs()->GetAs<SubGraphDef>(i), ctx);
    if (ret != RET_OK) {
      MS_LOGE("run npu pass failed");
      return ret;
    }
  }

  RebuildDepends();
  return RET_OK;
}

Graph::Graph() {}

Graph::~Graph() {
  for (size_t i = 0; i < subgraphs.size(); i++) {
    delete subgraphs[i];
  }
  subgraphs.clear();
}

int Graph::Build(const GraphDef *graphDef, const InnerContext *ctx) {
  if (graphDef == nullptr) {
    MS_LOGE("graphDef is null");
    return RET_NULL_PTR;
  }

  for (size_t i = 0; i < graphDef->subgraphs()->size(); i++) {
    SubGraph *subGraph = SubGraph::CreateSubGraph(graphDef->subgraphs()->GetAs<SubGraphDef>(i), ctx);
    if (subGraph == nullptr) {
      MS_LOGE("converter subgraph failed");
      return RET_ERROR;
    }
    subgraphs.push_back(subGraph);
  }

  return RET_OK;
}

Vector<Tensor *> Graph::GetInputs() { return subgraphs[0]->GetInputs(); }

Vector<Tensor *> Graph::GetOutputs() {
  return subgraphs[subgraphs.size() - 1]->GetOutputs();
}

Vector<Pair<String, Vector<Tensor *>>> Graph::MoveOutputsMap() {
  return subgraphs[subgraphs.size() - 1]->MoveOutputsMap();
}

void Graph::FreeAllTensors() {
  for (size_t i = 0; i < subgraphs.size(); i++) {
    subgraphs[i]->FreeAllTensors();
  }
}

Vector<SubGraph *> *Graph::Subgraphs() { return &subgraphs; }

void Graph::RebuildDepends() {
  return;
}

int Graph::Resize(const Vector<Tensor *> &resizedIn) {
  subgraphs[0]->Resize(resizedIn);
  return 0;
}

SubGraph::SubGraph() {}

SubGraph::~SubGraph() {
  for (size_t iter = 0; iter != nodes.size(); iter++) {
    delete nodes[iter];
  }
  nodes.clear();

  for (size_t i = 0; i < allTensors.size(); i++) {
    delete allTensors[i];
  }
  allTensors.clear();
#ifdef USE_HIAI_DDK
  for (auto hiaiModelManagerClient : hiaiModelManagerClients) {
    NpuModelMgr::GetInstance()->DeleteClient(hiaiModelManagerClient);
  }
  hiaiModelManagerClients.clear();
#endif
}

int SubGraph::Resize(const Vector<Tensor *> &resizedIn) {
  for(size_t i = 0; i < resizedIn.size(); i++){
    inputs[i]->SetDims(resizedIn[i]->GetDims());
    inputs[i]->ReallocData();
  }

  return 0;
}


SubGraph *SubGraph::CreateSubGraph(const SubGraphDef *subGraphDef, const InnerContext *ctx) {
  SubGraph* subGraph = new SubGraph();
  if (subGraph == nullptr) {
    MS_LOGE("subGraph malloc fail");
    return nullptr;
  }

  auto ret = subGraph->Build(subGraphDef, ctx);
  if (ret != RET_OK) {
    MS_LOGE("subGraph Build fail: %d", ret);
    return nullptr;
  }

  return subGraph;
}

int SubGraph::Build(const SubGraphDef *subGraphDef, const InnerContext *ctx) {
  if (subGraphDef == nullptr) {
    MS_LOGE("subGraph is null");
    return RET_NULL_PTR;
  }

  if (subGraphDef == nullptr) {
    MS_LOGE("subGraphDef is nullptr");
    return RET_ERROR;
  }


  int ret = ConvertIndex(subGraphDef->inputIndex(), &inputIndices);
  if (ret != RET_OK) {
    MS_LOGE("ConverterInputIndex fail: %d", ret);
    return ret;
  }
  MS_LOGD("converter inputIndex succ");

  ret = ConvertIndex(subGraphDef->outputIndex(), &outputIndices);
  if (ret != RET_OK) {
    MS_LOGE("ConverterOutputIndex fail: %d", ret);
    return ret;
  }
  MS_LOGD("converter outputIndex succ");

  ret = ConvertAllTensor(subGraphDef->allTensors());
  if (ret != RET_OK) {
    MS_LOGE("ConverterAllTensor fail: %d", ret);
    return ret;
  }
  MS_LOGD("converter AllTensor succ");

  auto opDefs = subGraphDef->nodes();
  uint32_t opCount = opDefs->size();
  nodes.resize(opCount);
  for (uint32_t i = 0; i < opCount; i++) {
    auto opDef = opDefs->GetAs<OpDef>(i);
    Node* node = new Node(opDef);
    node->InitOp(*opDef, allTensors, ctx);
    nodes[i] = node;
  }

  for(size_t i = 0; i < allTensors.size(); i++){
    int from = -1;
    Vector<size_t> to;
    to.reserve(100);
    for(size_t p = 0; p < nodes.size(); p++){
      for(size_t index = 0; index < nodes[p]->outputIndex.size(); index++){
        if(nodes[p]->outputIndex[index] == i){
          from = p;
          break;
        }
      }

      for(size_t index = 0; index < nodes[p]->inputIndex.size() && (from >= 0); index++){
        if(nodes[p]->inputIndex[index] == i){
          to.push_back(p);
        }
      }
    }
    if(from >= 0){
      for(size_t index = 0; index < to.size(); index++){
        nodes[from]->AddOutEdge(nodes[to[index]]);
        nodes[to[index]]->AddInEdge(nodes[from]);
      }
    }
  }

  //Init input tensors
  inputs.resize(inputIndices.size());
  for(size_t i = 0; i < inputIndices.size(); i++){
    inputs[i] = allTensors[inputIndices[i]];
    inputs[i]->MallocData();
  }
  outputs.resize(outputIndices.size());
  for(size_t i = 0; i < outputIndices.size(); i++){
    outputs[i] = allTensors[outputIndices[i]];
  }

  if (subGraphDef->name() != nullptr) {
    graphName_ = String(subGraphDef->name()->c_str());
  }

  TopologicalSort();

  MS_LOGD("build graph succ %s", graphName_.c_str());
  return RET_OK;
}

int SubGraph::ConvertIndex(const flatbuffers::Vector<uint32_t> *srcIndex, Vector<uint32_t> *dstIndex) {
  if (srcIndex == nullptr) {
    MS_LOGE("param is null");
    return RET_ERROR;
  }

  dstIndex->resize(srcIndex->size());
  for(size_t i = 0; i < srcIndex->size(); i++){
    (*dstIndex)[i] = (*srcIndex)[i];
  }

  return RET_OK;
}

int SubGraph::ConvertAllTensor(const flatbuffers::Vector<flatbuffers::Offset<TensorDef>> *srcTensors) {
  if (srcTensors == nullptr) {
    MS_LOGE("param is null");
    return RET_ERROR;
  }

  uint32_t tensorsSize = srcTensors->size();

  allTensors.clear();
  allTensors.reserve(tensorsSize);
  for (uint32_t i = 0; i < tensorsSize; i++) {
    auto tensorDef = srcTensors->GetAs<TensorDef>(i);
    auto tensor = Tensor::CopyFromTensorDef(tensorDef);
    if (tensor == nullptr) {
      return RET_ERROR;
    }
    allTensors.push_back(tensor);
  }
  return RET_OK;
}

Vector<Pair<String, Vector<Tensor *>>> SubGraph::MoveOutputsMap() {
  Vector<Pair<String, Vector<Tensor *>>> ret;
  for (size_t i = 0; i < nodes.size(); i++) {
    Node* node = nodes[i];
    if(node->GetAllOutEdges().size() == 0){
      Pair<String, Vector<Tensor*>> t;
      t.t1 = node->id;
      auto out = node->GetOutputTensors();
      Vector<Tensor *> outTensors(out.size());
      for(size_t c = 0; c < out.size(); c++){
        //move = (copy and free old)
        Tensor* copy = new Tensor(*out[c]);
        out[c]->ResetData();
        outTensors[c] = copy;
      }
      t.t2 = outTensors;
      ret.push_back(t);
    }
  }
  return ret;
}

Vector<Tensor *>& SubGraph::GetInputs() {
 return inputs;
}

Vector<Tensor *>& SubGraph::GetOutputs() {
  return outputs;
}


void SubGraph::FreeAllTensors() {
  for (size_t i = 0;  i < allTensors.size(); i++) {
    if (allTensors[i] != nullptr) {
      auto refcount = allTensors[i]->RefCount();
      if (refcount != MSCONST_WEIGHT_REFCOUNT) {
        allTensors[i]->FreeData();
      }
    }
  }
}

const Vector<uint32_t> *SubGraph::GetInputIndices() const { return &inputIndices; }

const Vector<uint32_t> *SubGraph::GetOutputIndices() const { return &outputIndices; }

bool SubGraph::IsInputIndex(uint32_t i) {
  for(size_t pos = 0; pos < inputIndices.size(); pos++){
    if(inputIndices[pos] == i){
      return true;
    }
  }
  return false;
}

bool SubGraph::IsOutputIndex(uint32_t i) {
  for(size_t pos = 0; pos < outputIndices.size(); pos++){
    if(outputIndices[pos] == i){
      return true;
    }
  }
  return false;
}

Node *SubGraph::HorizontalFusionNode(Node *node1, Node *node2) {
 return nullptr;
}

Vector<Node *> SubGraph::TopologicalSort() {
  return nodes;
}

bool SubGraph::IsInputTensor(Tensor *tensor) {
  for (size_t i = 0; i <  inputs.size(); i++) {
    if (tensor == inputs[i]) {
      return true;
    }
  }

  return false;
}

bool SubGraph::IsOutputTensor(Tensor *tensor) {
  for (size_t i = 0; i <  outputs.size(); i++) {
    if (tensor == outputs[i]) {
      return true;
    }
  }

  return false;
}

#ifdef USE_HIAI_DDK
int SubGraph::RebuildNPUIR() {
  for (auto hiaiModelManagerClient : hiaiModelManagerClients) {
    auto ret = NpuModelMgr::GetInstance()->RebuildIR(hiaiModelManagerClient);
    if (ret != RET_OK) {
      return ret;
    }
  }
  return RET_OK;
}
#endif

}  // namespace predict_c
}  // namespace mindspore
