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

#include "pipeline/pynative/grad/function.h"
#include "mindspore/ops/kernel/functions/auto_generate/functions.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore::pynative {
namespace autograd {
class MultiInputOp : public Function<MultiInputOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *context, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    auto out1 = kernel::pyboost::add(input, other);
    auto out2 = kernel::pyboost::mul(out1, other);
    return out2;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *context, BaseTensorPtrList grad_output) {
    auto one = std::make_shared<tensor::Tensor>(1.0);
    auto two = std::make_shared<tensor::Tensor>(2.0);
    return {kernel::pyboost::mul(grad_output[0], one), kernel::pyboost::mul(grad_output[1], two)};
  }
};

class MultiInputErrorOp : public Function<MultiInputErrorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *context, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    return kernel::pyboost::add(input, other);
  }

  static BaseTensorPtrList Backward(CppFunctionContext *context, BaseTensorPtrList grad_output) {
    return {grad_output[0]};
  }
};

class InputHasNotTensorOp : public Function<InputHasNotTensorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *context, const BaseTensorPtr &input, const bool mode,
                               const BaseTensorPtr &other) {
    if (mode) {
      return kernel::pyboost::add(input, other);
    }
    return kernel::pyboost::mul(input, other);
  }

  static BaseTensorPtrList Backward(CppFunctionContext *context, BaseTensorPtrList grad_output) {
    auto one = std::make_shared<tensor::Tensor>(1.0);
    auto two = std::make_shared<tensor::Tensor>(2.0);
    BaseTensorPtr grad1 = kernel::pyboost::mul(grad_output[0], one);
    BaseTensorPtr grad2 = kernel::pyboost::mul(grad_output[0], two);
    return {grad1, nullptr, grad2};
  }
};

class InputHasNotTensorErrorOp : public Function<InputHasNotTensorErrorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *context, const BaseTensorPtr &input, const bool mode,
                               const BaseTensorPtr &other) {
    auto output2 = kernel::pyboost::mul(input, other);
    context->saved_data["mode"] = std::make_shared<BoolImm>(mode);
    return output2;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *context, BaseTensorPtrList grad_output) {
    BaseTensorPtr grad1 = nullptr, grad2 = nullptr;
    auto one = std::make_shared<tensor::Tensor>(1.0);
    auto two = std::make_shared<tensor::Tensor>(2.0);
    auto mode = context->saved_data["mode"]->cast<BoolImmPtr>()->value();
    if (mode) {
      grad1 = kernel::pyboost::mul(grad_output[0], one);
      grad2 = kernel::pyboost::mul(grad_output[0], two);
      return {grad1, grad2, nullptr};
    } else {
      grad1 = kernel::pyboost::mul(grad_output[0], two);
      grad2 = kernel::pyboost::mul(grad_output[0], one);
      return {grad1, grad2};
    }
  }
};

class SaveTensorOp : public Function<SaveTensorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *context, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    auto output = kernel::pyboost::add(input, other);
    context->SaveForBackward({input, other});
    return output;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *context, BaseTensorPtrList grad_output) {
    BaseTensorPtrList saved_tensors = context->GetSavedTensors();
    return {saved_tensors[1], saved_tensors[0]};
  }
};

class IsNeedGradOp : public Function<IsNeedGradOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *context, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    auto output = kernel::pyboost::add(input, input);
    return output;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *context, BaseTensorPtrList grad_output) {
    assert(context->NeedsInputGrad(1) == false);
    return {grad_output[0], nullptr};
  }
};

BaseTensorPtr multi_input_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return MultiInputOp::Apply(input, other);
}

BaseTensorPtr multi_input_error_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return MultiInputErrorOp::Apply(input, other);
}

BaseTensorPtr input_has_not_tensor_op(const tensor::BaseTensorPtr &input, const bool mode,
                                      const tensor::BaseTensorPtr &other) {
  return InputHasNotTensorOp::Apply(input, mode, other);
}

BaseTensorPtr input_has_not_tensor_error_op(const tensor::BaseTensorPtr &input, const bool mode,
                                            const tensor::BaseTensorPtr &other) {
  return InputHasNotTensorErrorOp::Apply(input, mode, other);
}
}  // namespace autograd

void RegisterCustomizeCppFunction(py::module *m) {
  (void)m->def("multi_input_op", &mindspore::pynative::autograd::multi_input_op);
  (void)m->def("multi_input_error_op", &mindspore::pynative::autograd::multi_input_error_op);
  (void)m->def("input_has_not_tensor_op", &mindspore::pynative::autograd::input_has_not_tensor_op);
  (void)m->def("input_has_not_tensor_error_op", &mindspore::pynative::autograd::input_has_not_tensor_error_op);
}

}  // namespace mindspore::pynative
