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

#ifndef PREDICT_SRC_GRAPH_EXECUTION_H_
#define PREDICT_SRC_GRAPH_EXECUTION_H_

#include "common_c/mslog.h"
#include "csrc/graph.h"
#include "cinclude/errorcode.h"
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "csrc/node.h"

namespace mindspore {
namespace predict_c {
class GraphExecution {
 public:
  explicit GraphExecution(const InnerContext *ctx);
  GraphExecution(Graph *staticGraph, const InnerContext *ctx);
  virtual ~GraphExecution();

  virtual int Run(const Vector<Tensor *> &inputs, const TensorCallBack &before = nullptr,
                  const TensorCallBack &after = nullptr);

 protected:
  Graph *graph;
  const InnerContext *_ctx;
  Vector<Tensor *> outputTensors;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_GRAPH_EXECUTION_H_
