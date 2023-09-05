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
#ifndef MINDSPORE_CORE_OPS_SHAPE_PACKET_H_
#define MINDSPORE_CORE_OPS_SHAPE_PACKET_H_

#include <vector>
#include <memory>
#include <utility>
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "ops/base_operator.h"
#include "mindapi/base/macros.h"

namespace mindspore {
constexpr auto kAttrSymbolEngine = "symbol_engine";
constexpr auto kAttrFuncGraph = "func_graph";
constexpr auto kAttrDependIndices = "value_depend_indices";
class MIND_API SymbolEngine : public Value {
 public:
  MS_DECLARE_PARENT(SymbolEngine, Value)
  bool operator==(const Value &rhs) const override { return &rhs == this; }

  virtual bool ShapeEqual(const std::pair<AnfNodePtr, size_t> &a, const std::pair<AnfNodePtr, size_t> &b) = 0;
  virtual bool Propagate(const AbstractBasePtrList &inputs) = 0;
  virtual ShapeArray QueryShape(const AnfNodePtr &node) = 0;
  virtual ShapeArray QueryValue(const AnfNodePtr &node) = 0;
  virtual std::vector<std::string> QuerySymbolicShape(const AnfNodePtr &node) = 0;
  virtual void QuerySymbolExpr(const AnfNodePtr &node,
                               std::unordered_map<std::string, std::string> *symbol_expr_map) = 0;
};
using SymbolEnginePtr = std::shared_ptr<SymbolEngine>;

namespace ops {
class MIND_API ShapePacket : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(ShapePacket);
  ShapePacket() : BaseOperator("ShapePacket") { InitIOName({"inputs"}, {"outputs"}); }

  SymbolEnginePtr get_symbol_engine() const;
  void set_symbol_engine(const SymbolEnginePtr &mng);
  FuncGraphPtr get_func_graph() const;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SHAPE_PACKET_H_
