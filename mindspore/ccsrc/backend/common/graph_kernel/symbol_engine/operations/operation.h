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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_OPERATION_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_OPERATION_H_
#include <memory>
#include <vector>

#include "backend/common/graph_kernel/symbol_engine/symbol.h"
#include "backend/common/graph_kernel/symbol_engine/utils.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops {
class Operation : public std::enable_shared_from_this<Operation> {
 public:
  class Emitter;
  explicit Operation(SymbolPtrList &&inputs) : inputs_(inputs) {}
  virtual ~Operation() = default;

  void Init();
  inline void Run() {
    MS_LOG(DEBUG) << ">>> Run operation " << ToString();
    MS_EXCEPTION_IF_NULL(output_);
    DoEvalOnRun();
    MS_LOG(DEBUG) << "<<< Run result of [" << type_name() << "] : " << output_->ToString();
  }

  const SymbolPtrList &inputs() const { return inputs_; }
  const SymbolPtr &input(size_t i) const {
    if (i >= inputs_.size()) {
      MS_LOG(INTERNAL_EXCEPTION) << "The index " << i << " is out of range of the inputs size " << inputs_.size();
    }
    return inputs_[i];
  }
  size_t input_num() const { return inputs_.size(); }
  const SymbolPtr &output() const { return output_; }
  template <typename T>
  const T *input_as_ptr(size_t i) const {
    const T *p = input(i)->as<T>();
    if (p == nullptr) {
      MS_LOG(INTERNAL_EXCEPTION) << "Convert failed for input " << i << " of " << type_name();
    }
    return p;
  }
  template <typename T>
  T *output_as_ptr() const {
    if (output_ == nullptr) {
      MS_LOG(INTERNAL_EXCEPTION) << "The output of " << type_name() << " is not initialized.";
    }
    T *p = output_->as<T>();
    if (p == nullptr) {
      MS_LOG(INTERNAL_EXCEPTION) << "Convert failed for output of " << type_name();
    }
    return p;
  }

  bool need_eval() const { return need_eval_; }

  virtual std::string type_name() const = 0;
  virtual std::string ToString() const { return type_name() + SymbolListToStr(inputs(), "(", ")"); }

 protected:
  virtual SymbolPtr DoEval() {
    MS_EXCEPTION(NotImplementedError) << "'DoEval' of " << type_name() << " is not implemented.";
  }
  virtual void DoEvalOnInit() { output_ = DoEval(); }
  virtual void DoEvalOnRun() { output_->Update(DoEval()); }
  bool is_init() const { return is_init_; }
  void SetNoEval() {
    if (is_init_) {
      need_eval_ = false;
    }
  }

  SymbolPtr GenInt(int64_t v) { return IntSymbol::Make(v, shared_from_this()); }
  SymbolPtr GenVInt() { return IntSymbol::Make(shared_from_this()); }
  SymbolPtr GenList(const SymbolPtrList &list) { return ShapeSymbol::Make(list, shared_from_this()); }
  SymbolPtr GenList(SymbolPtrList &&list) { return ShapeSymbol::Make(list, shared_from_this()); }
  SymbolPtr GenList(const std::initializer_list<SymbolPtr> &list) {
    return ShapeSymbol::Make(list, shared_from_this());
  }
  SymbolPtr GenVList() { return ShapeSymbol::Make(shared_from_this()); }

  SymbolPtr GenVIntList(size_t n) {
    SymbolPtrList list(n);
    std::generate(list.begin(), list.end(), [this]() { return this->GenVInt(); });
    return GenList(list);
  }
  SymbolPtr FromShape(const ShapeVector &shape, bool real_value = false) {
    return ShapeSymbol::FromShape(shape, real_value, shared_from_this());
  }

  Emitter *emitter_{nullptr};
  SymbolPtr output_{nullptr};

 private:
  SymbolPtrList inputs_;
  bool is_init_{true};
  bool need_eval_{true};
};

class Operation::Emitter {
 public:
  explicit Emitter(OpPtrList *op_list = nullptr) : ops_(op_list) {}
  ~Emitter() = default;

  // Unbind the op_list. After that, new operations won't be added to op_list.
  void UnbindOps() { ops_ = nullptr; }

  SymbolPtr Emit(const OpPtr &op) {
    op->emitter_ = this;
    op->Init();
    if (ops_ != nullptr && op->need_eval()) {
      (void)ops_->emplace_back(op);
    }
    return op->output();
  }

 protected:
  OpPtrList *ops_;
};
}  // namespace ops
using OperationEmitter = ops::Operation::Emitter;
}  // namespace mindspore::graphkernel::symbolshape
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_OPERATIONS_OPERATION_H_
