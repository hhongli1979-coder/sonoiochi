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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_INFERSHAPE_OP_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_INFERSHAPE_OP_H_
#include <memory>
#include <vector>

#include "backend/common/graph_kernel/symbol_engine/symbol.h"
#include "backend/common/graph_kernel/symbol_engine/utils.h"
#include "backend/common/graph_kernel/symbol_engine/operations/operation.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops::infershape {
class RealShape : public Operation {
 public:
  explicit RealShape(const SymbolPtr &inp) : Operation({inp}) {}
  ~RealShape() override = default;
  std::string type_name() const override { return "RealShape"; }

 protected:
  SymbolPtr DoEval() override;
};

class BinElemwise : public Operation {
 public:
  BinElemwise(const SymbolPtr &lhs, const SymbolPtr &rhs) : Operation({lhs, rhs}) {}
  ~BinElemwise() override = default;

  std::string type_name() const override { return "BinElemwise"; }

 protected:
  SymbolPtr DoEval() override;
};

class Reduce : public Operation {
 public:
  Reduce(const SymbolPtr &inp, const SymbolPtr &axis, const SymbolPtr &keepdims, const SymbolPtr &skip_mode)
      : Operation({inp, axis, keepdims, skip_mode}) {}
  ~Reduce() override = default;

  std::string type_name() const override { return "Reduce"; }

 protected:
  SymbolPtr DoEval() override;
  bool GetAxisSet(const SymbolPtr &axis, int64_t rank, bool skip_mode, HashSet<int64_t> *axis_set) const;
};

#if 0
class Reshape : public Operation {
 public:
  Reshape(const SymbolPtr &input, const SymbolPtr &shape) : Operation({input, shape}) {}
  ~Reshape() override = default;

  std::string type_name() const override { return "Reshape"; }

 protected:
  SymbolPtr DoEval() override;
  OpPtrList inner_ops_;
};

class MatMul : public Operation {
 public:
  MatMul(bool has_batch, const SymbolPtr &a, const SymbolPtr &b, const SymbolPtr &transpose_a,
         const SymbolPtr &transpose_b)
      : Operation({a, b, transpose_a, transpose_b}), has_batch_(has_batch) {}
  ~MatMul() override = default;
  std::string type_name() const override { return has_batch_ ? "BatchMatMul" : "MatMul"; }

 protected:
  SymbolPtr DoEval() override;
  bool has_batch_;
};
#endif
}  // namespace ops::infershape
}  // namespace mindspore::graphkernel::symbolshape
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_INFERSHAPE_OP_H_
