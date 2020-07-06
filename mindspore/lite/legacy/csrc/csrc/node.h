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

#ifndef PREDICT_SRC_NODE_H_
#define PREDICT_SRC_NODE_H_

#include "cinclude/session.h"
#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
class Node {
 public:
  explicit Node(const OpDef *nodeDef);
  virtual ~Node();
  String ID();
  String Type();

  void AddInEdge(Node *node);
  void AddOutEdge(Node *node);

  Vector<Node *> &GetAllOutEdges();
  Vector<Node *> &GetAllInEdges();

  Vector<Tensor *>& GetOutputTensors();
  Vector<Tensor *>& GetInputTensors();

  virtual int InitOp(const OpDef &opDef, const Vector<Tensor *> &allTensors, const InnerContext *ctx);
  virtual int Run(const InnerContext *ctx);
  virtual int RunWithCallback(const TensorCallBack &before, const TensorCallBack &after, const InnerContext *ctx);
  virtual int MallocOutput();
  virtual int ReallocOutput();
  virtual void FreeInput();
  virtual int InferShape();
  virtual int ReSize();
  OP_ARCH OpArch();
  OpT OpType();
  OpBase *OP() { return op; };
#ifdef SUPPORT_NPU
  Unique_ptr<ge::Operator> GetNpuOp();
#endif

 protected:
  void SetTensors(const OpDef *nodeDef, const Vector<Tensor *> &allTensors);
  friend class GraphExecution;
  friend class SubGraph;
  String id;
  String type_;
  OpBase *op = nullptr;
  Vector<size_t> inputIndex;
  Vector<Tensor*> inputs;
  Vector<size_t> outputIndex;
  Vector<Tensor*> outputs;
  Vector<Node *> inEdges;
  Vector<Node *> outEdges;
  OpDesc opDesc;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_NODE_H_
