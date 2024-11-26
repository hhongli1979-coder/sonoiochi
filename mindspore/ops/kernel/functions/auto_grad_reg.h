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
class BACKEND_EXPORT TransposeAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const tensor::BaseTensorPtr &,
                                          const ValueTuplePtr &, const tensor::BaseTensorPtr &)>;
  static TransposeAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register TransposeAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};

class BACKEND_EXPORT AddmmAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const tensor::BaseTensorPtr &,
                                          const tensor::BaseTensorPtr &, const tensor::BaseTensorPtr &,
                                          const ScalarPtr &, const ScalarPtr &, const tensor::BaseTensorPtr &)>;
  static AddmmAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register AddmmAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};

class BACKEND_EXPORT ReshapeAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const ValueTuplePtr &,
                                          const tensor::BaseTensorPtr &)>;
  static ReshapeAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register ReshapeAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};

class BACKEND_EXPORT ViewAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const ValueTuplePtr &,
                                          const tensor::BaseTensorPtr &)>;
  static ViewAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register ViewAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};

class BACKEND_EXPORT MatMulExtAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const BaseTensorPtr &,
                                          const tensor::BaseTensorPtr &)>;
  static MatMulExtAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register MatMulExtAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};

class BACKEND_EXPORT AddAutoGradReg {
 public:
  using AutoGradFunc = std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const BaseTensorPtr &,
                                          const tensor::BaseTensorPtr &)>;
  static AddAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register AddAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};

class BACKEND_EXPORT ContiguousAutoGradReg {
 public:
  using AutoGradFunc =
    std::function<void(const kernel::pyboost::OpPtr &, const BaseTensorPtr &, const tensor::BaseTensorPtr &)>;
  static ContiguousAutoGradReg &Get();
  void Register(const AutoGradFunc &auto_grad) {
    MS_LOG(DEBUG) << "Register ContiguousAutoGrad";
    auto_grad_ = auto_grad;
  }

  const AutoGradFunc &auto_grad() {
    MS_EXCEPTION_IF_NULL(auto_grad_);
    return auto_grad_;
  }

 private:
  AutoGradFunc auto_grad_{nullptr};
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_AUTO_GRAD_REG_H_
