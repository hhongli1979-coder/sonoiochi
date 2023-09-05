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
#include "backend/common/graph_kernel/symbol_engine/operation_builder.h"
#include "ir/primitive.h"
#include "ops/math_ops.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops::builders {
void SymbolCache::InitInputs(const AnfNodePtrList &parameters) {
  inputs_.reserve(parameters.size());
  for (size_t i = 0; i < parameters.size(); i++) {
    auto &inp = inputs_.emplace_back(InputSymbol::Make(parameters[i]->abstract()));
    input_index_[parameters[i]] = i;
    MS_LOG(DEBUG) << "Init input [" << i << "]: " << parameters[i]->DebugString() << ". symbol is " << inp->ToString();
  }
}

bool SymbolCache::UpdateInputs(const AbstractBasePtrList &inputs) {
  if (inputs.size() != inputs_.size()) {
    MS_LOG(ERROR) << "The size of inputs should be equal to input symbol size, but got " << inputs.size() << " vs "
                  << inputs_.size();
    return false;
  }
  for (size_t i = 0; i < inputs.size(); i++) {
    inputs_[i]->SetAbstract(inputs[i]);
    MS_LOG(DEBUG) << "Update input [" << i << "] to " << inputs_[i]->ToString();
  }
  return true;
}

SymbolPtr OperationBuilder::RealShape(const AnfNodePtr &node) const {
  auto smbl = cache_->GetShape(node);
  if (smbl != nullptr) {
    return smbl;
  }
  auto real_node = cache_->RealNode(node);
  if (real_node->isa<Parameter>()) {
    smbl = EmitRealShape(cache_->GetInput(node));
  } else if (real_node->isa<ValueNode>()) {
    smbl = EmitRealShape(InputSymbol::Make(real_node->abstract()));
  } else {
    // node is a CNode
    MS_LOG(EXCEPTION) << "The shape of " << real_node->DebugString() << " does not exist in symbol cache.";
  }
  cache_->SetShape(node, smbl);
  return smbl;
}

SymbolPtr OperationBuilder::RealValue(const AnfNodePtr &node) const {
  auto smbl = cache_->GetValue(node);
  if (smbl != nullptr) {
    return smbl;
  }
  auto real_node = cache_->RealNode(node);
  if (real_node->isa<Parameter>()) {
    smbl = EmitRealValue(cache_->GetInput(node));
  } else if (real_node->isa<ValueNode>()) {
    smbl = EmitRealValue(InputSymbol::Make(real_node->abstract()));
  } else {
    // node is a CNode
    MS_LOG(EXCEPTION) << "The value of " << real_node->DebugString() << " does not exist in symbol cache.";
  }
  cache_->SetValue(node, smbl);
  return smbl;
}

SymbolPtr OperationBuilder::GetAttr(const std::string &attr_name) const {
  auto attr = GetCNodePrimitive(cnode_)->GetAttr(attr_name);
  if (attr == nullptr) {
    return nullptr;
  }
  if (attr->isa<BoolImm>()) {
    return BoolSymbol::Make(GetValue<bool>(attr));
  }
  if (attr->isa<IntegerImm>()) {
    return IntSymbol::Make(GetValue<int64_t>(attr));
  }
  if (attr->isa<ValueSequence>()) {
    return ShapeSymbol::FromShape(GetValue<std::vector<int64_t>>(attr), true);
  }
  MS_LOG(EXCEPTION) << "Only support {bool, int, int-list} attr, but got " << attr->ToString();
}
namespace {
InferFunc TransparentShape(size_t idx = 0) {
  return [idx](OperationBuilder *b) { return b->RealShape(b->node()->input(idx + 1)); };
}
SymbolPtr BinElemwiseShape(OperationBuilder *b) {
  auto lhs = b->RealShape(b->node()->input(1));
  auto rhs = b->RealShape(b->node()->input(2));
  return b->emitter()->Emit(std::make_shared<infershape::BinElemwise>(lhs, rhs));
}
SymbolPtr BinElemwiseValue(OperationBuilder *b) {
  // todo, call infervalue::BinElemwise
  return nullptr;
}
SymbolPtr ReduceShape(OperationBuilder *b) {
  auto input = b->RealShape(b->node()->input(1));
  auto axis = b->RealValue(b->node()->input(2));
  auto keep_dims = b->GetAttr(kAttrKeepDims);
  MS_EXCEPTION_IF_NULL(keep_dims);
  // the skip_mode only exists in ReduceSum
  auto skip_mode = b->GetAttr(kAttrSkipMode);
  if (skip_mode == nullptr) {
    skip_mode = BoolSymbol::Make(false);
  }
  return b->emitter()->Emit(std::make_shared<infershape::Reduce>(input, axis, keep_dims, skip_mode));
}

REG_OP_SYMBOL_BUILDER("Abs").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Cast").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Exp").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Log").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Neg").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Sqrt").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("ReLU").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Softmax").SetBuildShape({DependOn::kShape}, TransparentShape());
REG_OP_SYMBOL_BUILDER("BiasAdd").SetBuildShape({DependOn::kShape, DependOn::kNone}, TransparentShape());
REG_OP_SYMBOL_BUILDER("Pow").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("Add").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("Sub").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("Mul").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("Maximum").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("Minimum").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("Pow").SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape);
REG_OP_SYMBOL_BUILDER("RealDiv")
  .SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape)
  .SetBuildValue({DependOn::kValue, DependOn::kValue}, BinElemwiseValue);
REG_OP_SYMBOL_BUILDER("Div")
  .SetBuildShape({DependOn::kShape, DependOn::kShape}, BinElemwiseShape)
  .SetBuildValue({DependOn::kValue, DependOn::kValue}, BinElemwiseValue);
REG_OP_SYMBOL_BUILDER("ReduceSum").SetBuildShape({DependOn::kShape, DependOn::kValue}, ReduceShape);
REG_OP_SYMBOL_BUILDER("ReduceMax").SetBuildShape({DependOn::kShape, DependOn::kValue}, ReduceShape);
REG_OP_SYMBOL_BUILDER("ReduceMin").SetBuildShape({DependOn::kShape, DependOn::kValue}, ReduceShape);
}  // namespace
}  // namespace ops::builders
}  // namespace mindspore::graphkernel::symbolshape
