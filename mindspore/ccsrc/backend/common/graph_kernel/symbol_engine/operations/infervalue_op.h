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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_INFERVALUE_OP_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_INFERVALUE_OP_H_
#include <memory>
#include <vector>

#include "backend/common/graph_kernel/symbol_engine/symbol.h"
#include "backend/common/graph_kernel/symbol_engine/utils.h"
#include "backend/common/graph_kernel/symbol_engine/operations/operation.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops::infervalue {
class RealValue : public Operation {
 public:
  explicit RealValue(const SymbolPtr &inp) : Operation({inp}) {}
  ~RealValue() override = default;

  std::string type_name() const override { return "RealValue"; }

 protected:
  SymbolPtr DoEval() override;
};
#if 0
class StridedSlice : public Operation {
 public:
  StridedSlice(const SymbolPtr &x, const SymbolPtr &begin, const SymbolPtr &end, const SymbolPtr &strides)
      : Operation({x, IntToList(begin), IntToList(end), IntToList(strides)}) {}
  ~StridedSlice() override = default;

  std::string type_name() const override { return "StridedSlice"; }

 protected:
  SymbolPtr DoEval() override;
};

class BinElemwise : public Operation {
 public:
  using ScalarCalc = std::function<SymbolPtr(const SymbolPtr &, const SymbolPtr &)>;
  BinElemwise(const SymbolPtr &x, const SymbolPtr &y, const std::string &name, const ScalarCalc &scalar_calc)
      : Operation({x, y}), name_(name), scalar_calc_(scalar_calc) {}
  std::string type_name() const override { return name_; }

 protected:
  SymbolPtr DoEval() override;
  SymbolPtr ProcessListAndInt(const SymbolPtrList &x_list, const SymbolPtr &y_int);
  std::string name_;
  ScalarCalc scalar_calc_;
};
#endif
}  // namespace ops::infervalue
}  // namespace mindspore::graphkernel::symbolshape
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_INFERVALUE_OP_H_
