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

#include "operator/npu/npu_op_common.h"
#include "operator/npu/npu_subgraph_node.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#if USE_HIAI_DDK
#include "hiai_ir_build.h"
#endif
#include "npu_model_manager.h"
#include "npu_subgraph_node.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace mindspore {
namespace predict_c {
NPUGraphNode::~NPUGraphNode() {
  for (auto node : graph_) {
    delete node;
  }
  graph_.clear();
}

int NPUGraphNode::Build(SubGraph *graph, const Vector<Node *> &npuNodes, const InnerContext *ctx) {
  set_graph(graph, npuNodes);
  BuildInputOutEdges();
  BuildInputOutTensor();

  modelName = graph->GraphName() + NpuModelMgr::GetInstance()->GenerateModelName(ID());
  String key = "model_name";
  modelCtx_.AddPara(key, modelName);

  prePostOp_ = std::make_shared<OpBase>();
  prePostOp_->executeBufsBak.resize(inputs.size() + outputs.size());
  prePostOp_->inputSize = inputs.size();
  prePostOp_->outputSize = outputs.size();
  prePostOp_->quantType = QuantType_QUANT_NONE;
  prePostOp_->allocator = ctx->allocator;

  return RET_OK;
}

void NPUGraphNode::AddOutputNodes(Node *node) {
  auto iter = std::find(outputNodes_.begin(), outputNodes_.end(), node);
  if (iter == outputNodes_.end()) {
    outputNodes_.push_back(node);
  }
}

void NPUGraphNode::AddInputNodes(Node *node) {
  auto iter = std::find(inputNodes_.begin(), inputNodes_.end(), node);
  if (iter == inputNodes_.end()) {
    inputNodes_.push_back(node);
  }
}

void NPUGraphNode::BuildInputOutEdges() {
  for (auto node : graph_) {
    for (auto inEdge : node->GetAllInEdges()) {
      if (IsNPUGraphNode(inEdge)) {
        continue;
      }
      inEdge->ReplaceOutEdge(node, this);
      AddInEdge(inEdge);
      AddInputNodes(node);
    }
    if (IsModelInputNode(node)) {
      AddInputNodes(node);
    }

    for (auto outEdge : node->GetAllOutEdges()) {
      if (IsNPUGraphNode(outEdge)) {
        continue;
      }
      outEdge->ReplaceInEdge(node, this);
      AddOutEdge(outEdge);
      AddOutputNodes(node);
    }
    if (IsModelOutputNode(node)) {
      AddOutputNodes(node);
    }
  }
}

bool NPUGraphNode::IsModelInputNode(Node *node) {
  for (auto t : node->GetInputTensors()) {
    if (rootGraph_->IsInputTensor(t)) {
      return true;
    }
  }
  return false;
}

bool NPUGraphNode::IsModelOutputNode(Node *node) {
  for (auto t : node->GetOutputTensors()) {
    if (rootGraph_->IsOutputTensor(t)) {
      return true;
    }
  }
  return false;
}

void NPUGraphNode::BuildInputOutTensor() {
  for (auto node : inputNodes_) {
    for (auto tensor : node->GetInputTensors()) {
      if (!IsInputTensor(tensor)) {
        continue;
      }
      if (!IsContain(inputs, tensor)) {
        inputs.push_back(tensor);
      }
    }
  }
  for (auto node : outputNodes_) {
    for (auto tensor : node->GetOutputTensors()) {
      if (!IsOutputTensor(tensor)) {
        continue;
      }
      if (!IsContain(outputs, tensor)) {
        outputs.push_back(tensor);
      }
    }
  }
}

bool NPUGraphNode::IsNPUGraphNode(Node *node) {
  if (std::find(graph_.begin(), graph_.end(), node) != graph_.end()) {
    return true;
  }
  return false;
}

bool NPUGraphNode::IsInputTensor(Tensor *tensor) {
  if (rootGraph_->IsInputTensor(tensor)) {
    return true;
  }
  for (auto node : inEdges) {
    auto outputTensors = node->GetOutputTensors();
    if (std::find(outputTensors.begin(), outputTensors.end(), tensor) != outputTensors.end()) {
      return true;
    }
  }

  return false;
}

bool NPUGraphNode::IsOutputTensor(Tensor *tensor) {
  if (rootGraph_->IsOutputTensor(tensor)) {
    return true;
  }
  for (auto node : outEdges) {
    auto outputTensors = node->GetInputTensors();
    if (std::find(outputTensors.begin(), outputTensors.end(), tensor) != outputTensors.end()) {
      return true;
    }
  }

  return false;
}

int NPUGraphNode::BuildNpuOPInput() {
  int count = 0;
  inputGeNodes_.clear();
  for (auto node : graph_) {
    Vector<Unique_ptr<ge::Operator>> inputNpuOp;
    for (auto inTensor : node->GetInputTensors()) {
      if (IsInputTensor(inTensor)) {
        auto data = ConverterToNpuData(*inTensor, node->ID() + "_data_" + std::to_string(count++));
        inputGeNodes_.push_back(*data);
        inputNpuOp.push_back(data);
        continue;
      }
      bool found = false;
      auto inEdges = node->GetAllInEdges();
      for (auto edge : inEdges) {
        auto it = std::find(edge->GetOutputTensors().begin(), edge->GetOutputTensors().end(), inTensor);
        if (it != edge->GetOutputTensors().end()) {
          auto npuop = edge->GetNpuOp();
          if (npuop != nullptr) {
            inputNpuOp.push_back(npuop);
            found = true;
            break;
          } else {
            auto data = ConverterToNpuData(*inTensor, edge->ID() + "_data_" + std::to_string(count++));
            inputGeNodes_.push_back(*data);
            inputNpuOp.push_back(data);
            found = true;
            break;
          }
        }
      }
      if (!found) {
        if (inTensor->RefCount() != MSCONST_WEIGHT_REFCOUNT) {
          MS_LOGE("cannot find input tensor,node:%s,findTensor %zu,node inputTensor %zu", node->ID().c_str(),
                  inputNpuOp.size(), node->GetInputTensors().size());
          return RET_ERROR;
        }
        if (!(node->OpType() == OpT_Conv2D || node->OpType() == OpT_DeConv2D || node->OpType() == OpT_DepthwiseConv2D ||
              node->OpType() == OpT_DeDepthwiseConv2D)) {
          auto weightConst = std::make_shared<ge::op::Const>(node->ID() + "_data_" + std::to_string(count++));
          auto weightTensor = ConverterToNpuTensor(*inTensor);
#if USE_HIAI_DDK
          weightConst->set_attr_value(weightTensor);
#else
          weightConst->set_attr_value(*weightTensor.get());
#endif


          for (auto d : weightConst->GetInputDesc(0).GetShape().GetDims()) {
            MS_LOGE("name %s %zu %ld", weightConst->GetName().c_str(),
                    weightConst->GetInputDesc(0).GetShape().GetDims().size(), d);
          }

          inputNpuOp.push_back(weightConst);
        }
      }
    }

    auto op = node->OP();
    op->SetInputOp(node->GetInputTensors(), node->GetOutputTensors(), inputNpuOp);
  }
  return RET_OK;
}

Vector<ge::Operator> NPUGraphNode::GetGeNodes(const Vector<Node *> &nodes) {
  Vector<ge::Operator> geNodes;
  for (auto node : nodes) {
    geNodes.push_back(*node->GetNpuOp());
  }
  return geNodes;
}

int NPUGraphNode::RunWithCallback(const TensorCallBack &before, const TensorCallBack &after, const InnerContext *ctx) {
  auto ret = MallocOutput(ctx->allocator);
  if (ret != RET_OK) {
    MS_LOGE("MallocOutput failed: %d", ret);
    return ret;
  }

  CallBackParam callbackParam;
  callbackParam.nodeType = type_;
  callbackParam.nodeName = id;
  callbackParam.depends = depends;

  if (before(&inputs, &outputs, callbackParam)) {
    ret = prePostOp_->PreExecute(inputs, outputs, Format_NCHW);
    if (ret != RET_OK) {
      MS_LOGE("PreExecute failed");
      return ret;
    }
    ret = Execute(inputs, outputs);
    if (ret != RET_OK) {
      return ret;
    }

    ret = prePostOp_->PostExecute(inputs, outputs, Format_NCHW);
    if (ret != RET_OK) {
      MS_LOGE("PostExecute failed");
      return ret;
    }
  } else {
    MS_LOGW("======> before callback return false,skip the node %30s", callbackParam.nodeName.c_str());
  }

  callbackParam.opExecResult = ret;
  if (!after(&inputs, &outputs, callbackParam)) {
    MS_LOGW("======> after callback return false");
  }

  FreeInput();
  return ret;
}
int NPUGraphNode::Run(const InnerContext *ctx) {
  MS_LOGI("%s run start", id.c_str());
  auto ret = MallocOutput(ctx->allocator);
  if (ret != RET_OK) {
    MS_LOGE("MallocOutput failed: %d", ret);
    return ret;
  }
  ret = prePostOp_->PreExecute(inputs, outputs, Format_NCHW);
  if (ret != RET_OK) {
    MS_LOGE("PreExecute failed");
    return ret;
  }
  ret = Execute(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }

  ret = prePostOp_->PostExecute(inputs, outputs, Format_NCHW);
  if (ret != RET_OK) {
    MS_LOGE("PostExecute failed");
    return ret;
  }
  FreeInput();
  return RET_OK;
}

int NPUGraphNode::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
#ifdef USE_HIAI_DDK
  for (size_t i = 0; i < deviceCopyInputTensors.size(); i++) {
    (void)memcpy(static_cast<char *>(deviceCopyInputTensors[i]->GetBuffer()),
                    static_cast<char *>(inputs[i]->GetData()), deviceCopyInputTensors[i]->GetSize());
  }
  int istamp;
  MS_ASSERT(clientSync_ != nullptr);
  int ret = clientSync_->Process(modelCtx_, deviceInputTensors, deviceOutputTensors, 1000, istamp);
  if (ret) {
    MS_LOGE("Runmodel Failed!, ret=%d", ret);
    return RET_ERROR;
  }

  for (size_t i = 0; i < deviceOutputTensors.size(); i++) {
    (void)memcpy(static_cast<char *>(outputs[i]->GetData()),
                    static_cast<char *>(deviceOutputTensors[i]->GetBuffer()), deviceOutputTensors[i]->GetSize());
  }

#endif
  return RET_OK;
}

Vector<ge::Operator> NPUGraphNode::GetInputGeNodes() {
  Vector<ge::Operator> inputGeNodes = inputGeNodes_;
  return std::move(inputGeNodes);
}

Vector<ge::Operator> NPUGraphNode::GetOutputGeNodes() {
  Vector<ge::Operator> outputGeNodes = GetGeNodes(outputNodes_);
  return std::move(outputGeNodes);
}

String NPUGraphNode::GetModelName() { return this->modelName; }
#ifdef USE_HIAI_DDK
void NPUGraphNode::SetClientSync(Unique_ptr<hiai::AiModelMngerClient> client) {
  MS_ASSERT(client != nullptr);
  this->clientSync_ = client;
}

Unique_ptr<hiai::AiModelMngerClient> NPUGraphNode::GetHiaiModelManagerClient() { return clientSync_; }

void NPUGraphNode::SetInputDims(Vector<hiai::TensorDimension> &inputDimsIn) {
  this->inputDims = inputDimsIn;
  Vector<Unique_ptr<hiai::AiTensor>> inputAiTensors;
  inputAiTensors.resize(inputDims.size());
  for (int i = 0; i < inputDims.size(); i++) {
    inputAiTensors[i].reset(new hiai::AiTensor);
    inputAiTensors[i]->Init(&(inputDims[i]));
  }
  deviceInputTensors = inputAiTensors;
  deviceCopyInputTensors.clear();
  // TODO: fix multi inputs
  for (auto t : inputs) {
    auto dataSize = t->GetShapeSize() * sizeof(float);

    auto iter = inputAiTensors.begin();
    while (iter != inputAiTensors.end()) {
      if (dataSize == (*iter)->GetSize()) {
        deviceCopyInputTensors.push_back((*iter));
        inputAiTensors.erase(iter);
        break;
      }
      iter++;
    }
  }
}

void NPUGraphNode::SetOutputDims(Vector<hiai::TensorDimension> &outputDimsIn) {
  this->outputDims = outputDimsIn;
  deviceOutputTensors.resize(outputDims.size());
  for (int i = 0; i < outputDims.size(); i++) {
    deviceOutputTensors[i].reset(new hiai::AiTensor);
    deviceOutputTensors[i]->Init(&(outputDims[i]));
  }
}
#endif

int NPUGraphNode::InferShape() {
  for (auto node : graph_) {
    auto ret = node->InferShape();
    if (ret != RET_OK) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int NPUGraphNode::ReSize() {
  auto ret = BuildNpuOPInput();
  if (ret != RET_OK) {
    MS_LOGE("build npu op input fail");
    return ret;
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
