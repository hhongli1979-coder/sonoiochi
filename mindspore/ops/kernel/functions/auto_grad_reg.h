//
// Created by jojo on 24-11-18.
//

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_REG_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_REG_H_

#include <functional>
#include "mindspore/ops/kernel/common/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class TransposeAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const tensor::BaseTensorPtr &,
                                          const ValueTuplePtr &, const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};

class AddmmAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const tensor::BaseTensorPtr &,
                                          const tensor::BaseTensorPtr &, const tensor::BaseTensorPtr &,
                                          const ScalarPtr &, const ScalarPtr &, const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};

class ReshapeAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const ValueTuplePtr &,
                                          const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};

class ViewAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const ValueTuplePtr &,
                                          const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};

class MatMulExtAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const BaseTensorPtr &,
                                          const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};

class AddAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const BaseTensorPtr &,
                                          const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};

class ContiguousAutoGradReg {
 public:
  using AutoGradFunc =
    std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const tensor::BaseTensorPtr &)>;
  static void Register(const AutoGradFunc &auto_grad) { auto_grad_ = auto_grad; }

  static const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  inline static AutoGradFunc auto_grad_{nullptr};
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_REG_H_
