/**
 * Copyright 2020-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CALL_GRAPH_TRANSFORM_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CALL_GRAPH_TRANSFORM_H_

#include <vector>

#include "base/base.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/optimizer/graph_transform.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/optimizer_caller.h"

namespace mindspore {
namespace opt {
namespace irpass {

// fg(param1_sequence, param2)
// =>
// fg(param1_1, param1_2, ..., param1_n, param2)
// Transform graph call sequence inputs to flat inputs.
class GraphSequenceTransform : public AnfVisitor {
 public:
  GraphSequenceTransform() = default;
  ~GraphSequenceTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override;

 private:
  GraphSequenceParamTransform graph_transform_;
};

// {PrimPartial, G, Sequence_Xs}
// =>
// {kPrimPartial, G, TupleGetItem{Sequence_Xs,0}, SequenceGetItem{Sequence_Xs,1}, ..., TupleGetItem{Sequence_Xs,n}}
// transform partial's sequence binding args to flat inputs.
class PartialSequenceArgTransform : public AnfVisitor {
 public:
  PartialSequenceArgTransform() = default;
  ~PartialSequenceArgTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override;
};

// {G,Sequence_Xs}
// =>
// {G, TupleGetItem{Sequence_Xs,0}, TupleGetItem{Sequence_Xs,1}, ..., TupleGetItem{Sequence_Xs,n}}
// Transform call's sequence args to flat inputs.
class CallSequenceArgTransform : public AnfVisitor {
 public:
  CallSequenceArgTransform() = default;
  ~CallSequenceArgTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override;
};

class CallGraphSequenceTransform : public OptimizerCaller {
 public:
  CallGraphSequenceTransform();
  ~CallGraphSequenceTransform() override = default;
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override;

 private:
  bool has_sparse_tensor_ = false;
  bool AlreadyHasSparseComponent(const AnfNodePtr &node);
  std::vector<OptimizerCallerPtr> transformers_{};
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_CALL_GRAPH_TRANSFORM_H_
