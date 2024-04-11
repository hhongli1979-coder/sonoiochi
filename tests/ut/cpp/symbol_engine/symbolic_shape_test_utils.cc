/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "symbol_engine/symbolic_shape_test_utils.h"
#include "symbolic_shape/utils.h"

namespace mindspore::symshape {
ListSymbolPtr SymbolEngineImplTestHelper::BuildSymbolicShape(const CNodePtr &cnode) {
  symbol_engine_->emitter_ = std::make_unique<OperationEmitter>(&symbol_engine_->ops_);
  symbol_engine_->depend_status_map_[cnode].shape = true;
  symbol_engine_->BuildCNodeSymbol(cnode);
  symbol_engine_->depend_status_map_.erase(cnode);
  symbol_engine_->emitter_.reset(nullptr);
  return cnode->abstract()->GetSymbolicShape();
}

SymbolPtr SymbolEngineImplTestHelper::BuildSymbolicValue(const CNodePtr &cnode) {
  symbol_engine_->emitter_ = std::make_unique<OperationEmitter>(&symbol_engine_->ops_);
  symbol_engine_->depend_status_map_[cnode].value = true;
  symbol_engine_->BuildCNodeSymbol(cnode);
  symbol_engine_->depend_status_map_.erase(cnode);
  symbol_engine_->emitter_.reset(nullptr);
  return cnode->abstract()->GetSymbolicValue();
}

BaseShapePtr SymbolEngineImplTestHelper::ConvertSymbolToShape(const AnfNodePtr &node) {
  return mindspore::symshape::QueryShape(node->abstract());
}

ValuePtr SymbolEngineImplTestHelper::ConvertSymbolToValue(const AnfNodePtr &node) {
  return mindspore::symshape::QueryValue(node->abstract());
}
}  // namespace mindspore::symshape
