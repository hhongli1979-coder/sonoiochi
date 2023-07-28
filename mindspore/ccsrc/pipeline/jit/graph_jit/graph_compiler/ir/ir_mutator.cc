/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "ir_mutator.h"

namespace mindspore {
namespace jit {
namespace graph {
namespace ir {

IRMutator::FMutate &IRMutator::vtable() {  // NOLINT(*)
  static FMutate inst;
  return inst;
}

#define DEFINE_LEAF_NODE_MUTATE_(OP) \
  NodePtr IRMutator::Mutate_(const OP &node) { return node; }

DEFINE_LEAF_NODE_MUTATE_(ValuePtr)
DEFINE_LEAF_NODE_MUTATE_(ParameterPtr)

#define DEFINE_UN_NODE_MUTATE_(OP)             \
  NodePtr IRMutator::Mutate_(const OP &node) { \
    node->SetArg(Mutate(node->GetArg()));      \
    return node;                               \
  }

DEFINE_UN_NODE_MUTATE_(CastNodePtr)
DEFINE_UN_NODE_MUTATE_(InvertNodePtr)
DEFINE_UN_NODE_MUTATE_(NegativeNodePtr)
DEFINE_UN_NODE_MUTATE_(NotNodePtr)
DEFINE_UN_NODE_MUTATE_(ReturnNodePtr)
DEFINE_UN_NODE_MUTATE_(UnaryOperationPtr)

#define DEFINE_BIN_NODE_MUTATE_(OP)                 \
  NodePtr IRMutator::Mutate_(const OP &node) {      \
    node->SetLeftArg(Mutate(node->GetLeftArg()));   \
    node->SetRightArg(Mutate(node->GetRightArg())); \
    return node;                                    \
  }

DEFINE_BIN_NODE_MUTATE_(AddNodePtr)
DEFINE_BIN_NODE_MUTATE_(SubNodePtr)
DEFINE_BIN_NODE_MUTATE_(MulNodePtr)
DEFINE_BIN_NODE_MUTATE_(DivNodePtr)
DEFINE_BIN_NODE_MUTATE_(BitwiseNodePtr)
DEFINE_BIN_NODE_MUTATE_(CompareNodePtr)
DEFINE_BIN_NODE_MUTATE_(ContainsNodePtr)
DEFINE_BIN_NODE_MUTATE_(IsNodePtr)
DEFINE_BIN_NODE_MUTATE_(StoreNodePtr)
DEFINE_BIN_NODE_MUTATE_(UpdateNodePtr)
DEFINE_BIN_NODE_MUTATE_(BinaryOperationPtr)

#define DEFINE_N_NODE_MUTATE_(OP)                                                              \
  NodePtr IRMutator::Mutate_(const OP &node) {                                                 \
    auto nodes = node->GetArgs();                                                              \
    std::for_each(nodes.begin(), nodes.end(), [this](NodePtr &node) { node = Mutate(node); }); \
    return node;                                                                               \
  }

DEFINE_N_NODE_MUTATE_(LoadNodePtr)
DEFINE_N_NODE_MUTATE_(BuildNodePtr)
DEFINE_N_NODE_MUTATE_(CallNodePtr)
DEFINE_N_NODE_MUTATE_(FormatNodePtr)
DEFINE_N_NODE_MUTATE_(NaryOperationPtr)

NodePtr IRMutator::Mutate_(const FunctionNodePtr &node) {
  auto params = node->GetParameters();
  std::for_each(params.begin(), params.end(), [this](NodePtr &param) { param = Mutate(param); });
  auto nodes = node->GetNodes();
  std::for_each(nodes.begin(), nodes.end(), [this](NodePtr &node) { node = Mutate(node); });
  return node;
}

NodePtr IRMutator::Mutate_(const IfNodePtr &node) {
  node->SetCondition(Mutate(node->GetCondition()));
  auto nodes = node->GetThen();
  std::for_each(nodes.begin(), nodes.end(), [this](NodePtr &node) { node = Mutate(node); });
  nodes = node->GetThen();
  std::for_each(nodes.begin(), nodes.end(), [this](NodePtr &node) { node = Mutate(node); });
  return node;
}

NodePtr IRMutator::Mutate_(const WhileNodePtr &node) {
  node->SetCondition(Mutate(node->GetCondition()));
  auto nodes = node->GetBody();
  std::for_each(nodes.begin(), nodes.end(), [this](NodePtr &node) { node = Mutate(node); });
  return node;
}

NodePtr IRMutator::Mutate_(const SubscrNodePtr &node) {
  node->SetObject(node->GetObject());
  node->SetSubscr(node->GetSubscr());
  return node;
}

NodePtr IRMutator::Mutate_(const AttrNodePtr &node) {
  node->SetObject(node->GetObject());
  node->SetAttr(node->GetAttr());
  return node;
}

NodePtr IRMutator::Mutate_(const PairNodePtr &node) {
  node->SetFirst(node->GetFirst());
  node->SetSecond(node->GetSecond());
  return node;
}

STATIC_IR_FUNCTOR(IRMutator, vtable)
  .DISPATCH_TO_MUTATE(Value)
  .DISPATCH_TO_MUTATE(Parameter)
  .DISPATCH_TO_MUTATE(CastNode)
  .DISPATCH_TO_MUTATE(InvertNode)
  .DISPATCH_TO_MUTATE(NegativeNode)
  .DISPATCH_TO_MUTATE(NotNode)
  .DISPATCH_TO_MUTATE(ReturnNode)
  .DISPATCH_TO_MUTATE(UnaryOperation)
  .DISPATCH_TO_MUTATE(AddNode)
  .DISPATCH_TO_MUTATE(SubNode)
  .DISPATCH_TO_MUTATE(MulNode)
  .DISPATCH_TO_MUTATE(DivNode)
  .DISPATCH_TO_MUTATE(BitwiseNode)
  .DISPATCH_TO_MUTATE(CompareNode)
  .DISPATCH_TO_MUTATE(ContainsNode)
  .DISPATCH_TO_MUTATE(IsNode)
  .DISPATCH_TO_MUTATE(StoreNode)
  .DISPATCH_TO_MUTATE(UpdateNode)
  .DISPATCH_TO_MUTATE(BinaryOperation)
  .DISPATCH_TO_MUTATE(LoadNode)
  .DISPATCH_TO_MUTATE(BuildNode)
  .DISPATCH_TO_MUTATE(CallNode)
  .DISPATCH_TO_MUTATE(FormatNode)
  .DISPATCH_TO_MUTATE(NaryOperation)
  .DISPATCH_TO_MUTATE(FunctionNode)
  .DISPATCH_TO_MUTATE(IfNode)
  .DISPATCH_TO_MUTATE(WhileNode)
  .DISPATCH_TO_MUTATE(SubscrNode)
  .DISPATCH_TO_MUTATE(AttrNode)
  .DISPATCH_TO_MUTATE(PairNode);

}  // namespace ir
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
