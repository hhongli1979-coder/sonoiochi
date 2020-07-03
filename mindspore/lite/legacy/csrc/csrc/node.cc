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


#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#include "csrc/op_factory.h"
#include "csrc/node.h"

namespace mindspore {
namespace predict_c {
Node::Node(const OpDef *nodeDef) : 
id(String(nodeDef->name()->c_str())), type_(EnumNameOpT(GetOpType(*nodeDef))) {
  
}

Node::~Node() {
  if (op != nullptr) {
    delete op;
  }
}

String Node::ID() { return id; }

String Node::Type() { return type_; }

void Node::SetTensors(const OpDef *nodeDef, const Vector<Tensor *> &allTensors) {
  if (nodeDef == nullptr) {
    MS_LOGE("nodeDef is null");
    return;
  }

  auto inputIndex = nodeDef->inputIndex();
  if (inputIndex != nullptr) {
    this->inputIndex.resize(inputIndex->size());
    for(size_t i = 0; i < inputIndex->size(); i++){
      this->inputIndex[i] = (*inputIndex)[i];
    }
  }
  inputs.resize(inputIndex->size());
  for(size_t i = 0; i < inputIndex->size(); i++){
    inputs[i] = allTensors[(*inputIndex)[i]];
  }

  auto outputIndex = nodeDef->outputIndex();
  this->outputIndex.resize(outputIndex->size());
  for(size_t i = 0; i < outputIndex->size(); i++){
    this->outputIndex[i] = (*outputIndex)[i];
  }
  outputs.resize(outputIndex->size());
  for(size_t i = 0; i < outputIndex->size(); i++){
    outputs[i] = allTensors[(*outputIndex)[i]];
  }
}

void Node::AddInEdge(Node *node) {
  if (node == nullptr) {
    MS_LOGE("node is null");
    return;
  }
  for(size_t i = 0; i < inEdges.size(); i++){
    if(inEdges[i] == node){
      return ;
    }
  }
  inEdges.push_back(node);
}

void Node::AddOutEdge(Node *node) {
  if (node == nullptr) {
    MS_LOGE("node is null");
    return;
  }
  for(size_t i = 0; i < outEdges.size(); i++){
    if(outEdges[i] == node){
      return ;
    }
  }
  outEdges.push_back(node);
}

Vector<Node *> &Node::GetAllInEdges(){ return inEdges; }
Vector<Node *> &Node::GetAllOutEdges(){ return outEdges; }

Vector<Tensor *>& Node::GetOutputTensors() {
  return outputs;
}
Vector<Tensor *>& Node::GetInputTensors() {
  return inputs;
}

int Node::InitOp(const OpDef &opDef, const Vector<Tensor *> &allTensors, const InnerContext *ctx) {
  SetTensors(&opDef, allTensors);
  opDesc.type = GetOpType(opDef);
  if (ctx->deviceCtx.type == DT_NPU && (type_ != "Nchw2Nhwc" && type_ != "Nhwc2Nchw")) {
    opDesc.arch = OP_ARCH::kNPU;
    op = OpFactory::GetInstance()->GetOp(GetInputTensors(), GetOutputTensors(), opDef, ctx, opDesc);
    if (op != nullptr) {
      MS_LOGD("npu opName: %s, type: %s ", id.c_str(), type_.c_str());
      return RET_OK;
    }
  }
  opDesc.arch = OP_ARCH::kCPU;
  op = OpFactory::GetInstance()->GetOp(GetInputTensors(), GetOutputTensors(), opDef, ctx, opDesc);
  if (op == nullptr) {
    MS_LOGE("Can't find opName: %s, type: %s ", id.c_str(), type_.c_str());
    return RET_ERROR;
  }
  MS_LOGD("cpu opName: %s, type: %s ", id.c_str(), type_.c_str());
  return RET_OK;
}


int Node::Run(const InnerContext *ctx) {
  printf("run %s\n", id.c_str());
  MS_LOGD("%s run start", id.c_str());
  auto ret = MallocOutput();
  if (ret != RET_OK) {
    MS_LOGE("MallocOutput failed: %d", ret);
    return ret;
  }
  MS_ASSERT(op != nullptr);
  ret = op->Execute(GetInputTensors(), GetOutputTensors());
  if (ret != RET_OK) {
    return ret;
  }
  FreeInput();
  return RET_OK;
}

int Node::RunWithCallback(const TensorCallBack &before, const TensorCallBack &after, const InnerContext *ctx) {
  auto ret = MallocOutput();
  if (ret != RET_OK) {
    MS_LOGE("MallocOutput failed: %d", ret);
    return ret;
  }

  CallBackParam callbackParam;
  callbackParam.nodeType = type_;
  callbackParam.nodeName = id;

  if (before(&inputs, &outputs, callbackParam)) {
    ret = op->Execute(inputs, outputs);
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

int Node::InferShape() { return op->InferShape(GetInputTensors(), GetOutputTensors()); }
int Node::ReSize() { return op->ReSize(inputs, outputs); }

int Node::ReallocOutput() {
  for (size_t i = 0; i < outputs.size(); i++) {
    outputs[i]->ReallocData();
  }
  return 0;
}

int Node::MallocOutput() {
  size_t refCount = outEdges.size();
  for (size_t i = 0; i < outputs.size(); i++) {
    auto ret = outputs[i]->MallocData();
    outputs[i]->SetRefCount(refCount);
    if (ret != RET_OK) {
      MS_LOGE("MallocData failed: %d", ret);
      return ret;
    }
  }
  return RET_OK;
}

void Node::FreeInput() {
  for (size_t i = 0; i < inputs.size(); i++) {
    if (inputs[i]->RefCount() != MSCONST_WEIGHT_REFCOUNT) {
      inputs[i]->FreeData();
    }
  }
}

OP_ARCH Node::OpArch() { return opDesc.arch; }

OpT Node::OpType() { return opDesc.type; }


#ifdef SUPPORT_NPU
Unique_ptr<ge::Operator> Node::GetNpuOp() { return op->GetNpuOp(); }
#endif

}  // namespace predict_c
}  // namespace mindspore
