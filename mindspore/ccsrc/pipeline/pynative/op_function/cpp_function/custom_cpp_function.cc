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

#include <string>
#include "pipeline/pynative/grad/function.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore::pynative {
namespace autograd {
constexpr char CPP_FUNCTION_ERROR_MESSAGE[] = "C++ Custom Function Test Error";
class TestMultiInputOp : public Function<TestMultiInputOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    auto output = kernel::pyboost::mul(input, other);
    bool save_input = ctx->NeedGrad(input);
    bool save_other = ctx->NeedGrad(other);
    if (save_input || save_other) {
      ctx->SaveForBackward({save_input ? other : nullptr, save_other ? input : nullptr});
    }
    return output;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_outputs) {
    auto saved = ctx->GetSavedTensors();
    auto grad_output = grad_outputs[0];

    BaseTensorPtr grad_input1 = nullptr;
    BaseTensorPtr grad_input2 = nullptr;

    if (ctx->NeedsInputGrad(0)) {
      grad_input1 = kernel::pyboost::mul(grad_output, saved[0]);
    }
    if (ctx->NeedsInputGrad(1)) {
      grad_input2 = kernel::pyboost::mul(grad_output, saved[1]);
    }

    return {grad_input1, grad_input2};
  }
};

class TestMultiInputErrorOp : public Function<TestMultiInputErrorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    return kernel::pyboost::add(input, other);
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) { return {grad_output[0]}; }
};

class TestMultiInputMultiOutputOp : public Function<TestMultiInputMultiOutputOp> {
 public:
  static BaseTensorPtrList Forward(CppFunctionContext *ctx, const BaseTensorPtr &x, const BaseTensorPtr &y) {
    auto t = kernel::pyboost::mul(x, y);
    auto z = kernel::pyboost::add(x, y);
    return {t, z};
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    auto grad_t = grad_output[0];
    auto grad_z = grad_output[1];
    auto two = std::make_shared<tensor::Tensor>(2.0);
    auto three = std::make_shared<tensor::Tensor>(3.0);
    return {kernel::pyboost::mul(grad_t, three), kernel::pyboost::mul(grad_z, two)};
  }
};

class TestInputHasNotTensorOp : public Function<TestInputHasNotTensorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const bool mode,
                               const BaseTensorPtr &other) {
    if (mode) {
      return kernel::pyboost::add(input, other);
    }
    return kernel::pyboost::mul(input, other);
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    auto one = std::make_shared<tensor::Tensor>(1.0);
    auto two = std::make_shared<tensor::Tensor>(2.0);
    BaseTensorPtr grad1 = kernel::pyboost::mul(grad_output[0], one);
    BaseTensorPtr grad2 = kernel::pyboost::mul(grad_output[0], two);
    return {grad1, nullptr, grad2};
  }
};

class TestInputHasNotTensorErrorOp : public Function<TestInputHasNotTensorErrorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const bool mode,
                               const BaseTensorPtr &other) {
    auto output2 = kernel::pyboost::mul(input, other);
    ctx->saved_data["mode"] = std::make_shared<BoolImm>(mode);
    return output2;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    BaseTensorPtr grad1 = nullptr, grad2 = nullptr;
    auto one = std::make_shared<tensor::Tensor>(1.0);
    auto two = std::make_shared<tensor::Tensor>(2.0);
    auto mode = ctx->saved_data["mode"]->cast<BoolImmPtr>()->value();
    if (mode) {
      grad1 = kernel::pyboost::mul(grad_output[0], one);
      grad2 = kernel::pyboost::mul(grad_output[0], two);
    } else {
      grad1 = kernel::pyboost::mul(grad_output[0], two);
      grad2 = kernel::pyboost::mul(grad_output[0], one);
    }
    return {grad1, grad2, nullptr};
  }
};

class TestNeedGradOp : public Function<TestNeedGradOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    auto output = kernel::pyboost::mul(input, other);
    bool is_input_grad = ctx->NeedGrad(input);
    bool is_other_grad = ctx->NeedGrad(other);
    MS_EXCEPTION_IF_CHECK_FAIL(is_input_grad && is_other_grad, CPP_FUNCTION_ERROR_MESSAGE);
    ctx->SaveForBackward({input, other});
    return output;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_outputs) {
    auto saved = ctx->GetSavedTensors();
    bool is_input_grad = ctx->NeedGrad(saved[0]);
    bool is_other_grad = ctx->NeedGrad(saved[1]);
    MS_EXCEPTION_IF_CHECK_FAIL(is_input_grad && is_other_grad, CPP_FUNCTION_ERROR_MESSAGE);
    MS_EXCEPTION_IF_CHECK_FAIL(!ctx->NeedsInputGrad(0) && !ctx->NeedsInputGrad(1), CPP_FUNCTION_ERROR_MESSAGE);
    BaseTensorPtr grad_input1 = nullptr, grad_input2 = nullptr;
    auto grad = grad_outputs[0];

    if (is_input_grad) {
      grad_input1 = kernel::pyboost::mul(grad, saved[0]);
    }
    if (is_other_grad) {
      grad_input2 = kernel::pyboost::mul(grad, saved[1]);
    }
    return {grad_input1, grad_input2};
  }
};

class TestNeedsInputGradOp : public Function<TestNeedsInputGradOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    return kernel::pyboost::add(input, other);
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    bool is_input_needs_grad = ctx->NeedsInputGrad(0);
    bool is_other_needs_grad = ctx->NeedsInputGrad(1);
    MS_EXCEPTION_IF_CHECK_FAIL(is_input_needs_grad && !is_other_needs_grad, CPP_FUNCTION_ERROR_MESSAGE);
    BaseTensorPtr grad_input = nullptr, grad_other = nullptr;
    return {grad_output[0], grad_output[0]};
  }
};

class TestNeedsInputGradErrorOp : public Function<TestNeedsInputGradErrorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input) {
    auto output = kernel::pyboost::add(input, input);
    return output;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    auto input_need_grad = ctx->NeedsInputGrad(1);
    if (input_need_grad) {
      return {grad_output[0]};
    } else {
      return {nullptr};
    }
  }
};

class TestMaterializeGradsOp : public Function<TestMaterializeGradsOp> {
 public:
  static BaseTensorPtrList Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const bool is_material_grads) {
    ctx->saved_data["is_material_grads"] = std::make_shared<BoolImm>(is_material_grads);
    ctx->SetMaterializeGrads(is_material_grads);
    return {kernel::pyboost::add(input, input), kernel::pyboost::mul(input, input)};
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    bool is_material_grads = ctx->saved_data["is_material_grads"]->cast<BoolImmPtr>()->value();
    if (is_material_grads) {
      MS_EXCEPTION_IF_NULL(grad_output[1]);
    } else {
      MS_EXCEPTION_IF_CHECK_FAIL(grad_output[1] == nullptr, CPP_FUNCTION_ERROR_MESSAGE);
    }
    return {nullptr, nullptr};
  }
};

class TestInplaceMulOp : public Function<TestInplaceMulOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    kernel::pyboost::inplace_mul(input, other);
    ctx->MarkDirty({input});
    if (ctx->NeedGrad(input)) {
      ctx->SaveForBackward({other});
    }
    return input;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    BaseTensorPtr grad_input = nullptr;
    if (ctx->NeedsInputGrad(0)) {
      auto saved_tensor = ctx->GetSavedTensors();
      grad_input = kernel::pyboost::mul(grad_output[0], saved_tensor[0]);
    }
    return {grad_input};
  }
};

class TestDirtyInputNotReturnErrorOp : public Function<TestDirtyInputNotReturnErrorOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    kernel::pyboost::inplace_mul(input, other);
    ctx->MarkDirty({input});
    return other;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    return {grad_output[0], grad_output[0]};
  }
};

class TestDirtyMultiOutputOp : public Function<TestDirtyMultiOutputOp> {
 public:
  static BaseTensorPtrList Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    kernel::pyboost::inplace_mul(input, other);
    ctx->MarkDirty({input});
    return {input, kernel::pyboost::mul(input, other)};
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    return {grad_output[0], grad_output[0]};
  }
};

class TestMarkNoDiffOp : public Function<TestMarkNoDiffOp> {
 public:
  static BaseTensorPtr Forward(CppFunctionContext *ctx, const BaseTensorPtr &input, const BaseTensorPtr &other) {
    auto out = kernel::pyboost::mul(input, other);
    ctx->MarkNonDifferentiable({out});
    return out;
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    return {grad_output[0], grad_output[0]};
  }
};

class TestMarkInputNoDiffOp : public Function<TestMarkInputNoDiffOp> {
 public:
  static BaseTensorPtrList Forward(CppFunctionContext *ctx, const BaseTensorPtr &input) {
    auto out = kernel::pyboost::mul(input, input);
    ctx->MarkNonDifferentiable({input});
    return {input, out};
  }

  static BaseTensorPtrList Backward(CppFunctionContext *ctx, BaseTensorPtrList grad_output) {
    return {grad_output[0], ctx->NeedsInputGrad(0) ? grad_output[0] : nullptr};
  }
};

BaseTensorPtr test_multi_input_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return TestMultiInputOp::Apply(input, other);
}

BaseTensorPtr test_multi_input_error_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return TestMultiInputErrorOp::Apply(input, other);
}

BaseTensorPtrList test_multi_input_multi_output_op(const tensor::BaseTensorPtr &x, const tensor::BaseTensorPtr &y) {
  return TestMultiInputMultiOutputOp::Apply(x, y);
}

BaseTensorPtr test_input_has_not_tensor_op(const tensor::BaseTensorPtr &input, const bool mode,
                                           const tensor::BaseTensorPtr &other) {
  return TestInputHasNotTensorOp::Apply(input, mode, other);
}

BaseTensorPtr test_input_has_not_tensor_error_op(const tensor::BaseTensorPtr &input, const bool mode,
                                                 const tensor::BaseTensorPtr &other) {
  return TestInputHasNotTensorErrorOp::Apply(input, mode, other);
}

BaseTensorPtr test_need_grad_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return TestNeedGradOp::Apply(input, other);
}

BaseTensorPtr test_needs_input_grad_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &output) {
  return TestNeedsInputGradOp::Apply(input, output);
}

BaseTensorPtr test_needs_input_grad_error_op(const tensor::BaseTensorPtr &input) {
  return TestNeedsInputGradErrorOp::Apply(input);
}

BaseTensorPtrList test_materialize_grads_op(const tensor::BaseTensorPtr &input, const bool is_material_grads) {
  return TestMaterializeGradsOp::Apply(input, is_material_grads);
}

BaseTensorPtr test_inplace_mul_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return TestInplaceMulOp::Apply(input, other);
}

BaseTensorPtr test_dirty_input_not_return_error_op(const tensor::BaseTensorPtr &input,
                                                   const tensor::BaseTensorPtr &other) {
  return TestDirtyInputNotReturnErrorOp::Apply(input, other);
}

BaseTensorPtrList test_dirty_multi_output_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return TestDirtyMultiOutputOp::Apply(input, other);
}

BaseTensorPtr test_mark_no_diff_op(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &other) {
  return TestMarkNoDiffOp::Apply(input, other);
}

BaseTensorPtrList test_mark_input_no_diff_op(const tensor::BaseTensorPtr &input) {
  return TestMarkInputNoDiffOp::Apply(input);
}
}  // namespace autograd

void RegisterCustomizeCppFunction(py::module *m) {
  (void)m->def("test_multi_input_op", &autograd::test_multi_input_op);
  (void)m->def("test_multi_input_error_op", &autograd::test_multi_input_error_op);
  (void)m->def("test_multi_input_multi_output_op", &autograd::test_multi_input_multi_output_op);
  (void)m->def("test_input_has_not_tensor_op", &autograd::test_input_has_not_tensor_op);
  (void)m->def("test_input_has_not_tensor_error_op", &autograd::test_input_has_not_tensor_error_op);
  (void)m->def("test_need_grad_op", &autograd::test_need_grad_op);
  (void)m->def("test_needs_input_grad_op", &autograd::test_needs_input_grad_op);
  (void)m->def("test_needs_input_grad_error_op", &autograd::test_needs_input_grad_error_op);
  (void)m->def("test_materialize_grads_op", &autograd::test_materialize_grads_op);
  (void)m->def("test_inplace_mul_op", &autograd::test_inplace_mul_op);
  (void)m->def("test_dirty_input_not_return_error_op", &autograd::test_dirty_input_not_return_error_op);
  (void)m->def("test_dirty_multi_output_op", &autograd::test_dirty_multi_output_op);
  (void)m->def("test_mark_no_diff_op", &autograd::test_mark_no_diff_op);
  (void)m->def("test_mark_input_no_diff_op", &autograd::test_mark_input_no_diff_op);
}

}  // namespace mindspore::pynative
