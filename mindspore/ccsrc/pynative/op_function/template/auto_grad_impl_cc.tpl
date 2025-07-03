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

#include "op_def/auto_generate/gen_ops_def.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_reg.h"
#include "pynative/pynative_utils.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "pynative/grad/grad_utils.h"
#include "pynative/op_function/auto_grad_register.h"
${ops_inc}

namespace mindspore::pynative {
namespace {
inline AsyncStatus GetAsyncStatus() {
  const auto &op_status = kernel::pyboost::OpRunStatus::Get().op_status();
  AsyncStatus status = {
    op_status.disable_mix_precision,
    op_status.is_jit_compiling,
    op_status.custom_bprop_cell_count,
  };
  return status;
}

inline bool NeedAutoGrad() {
  MS_LOG(DEBUG) << "require grad " << kernel::pyboost::OpRunStatus::Get().RequireGrad();
  return kernel::pyboost::OpRunStatus::Get().RequireGrad();
}
}

void DoGradExpandDimsInner(const mindspore::tensor::TensorPtr &input_x_tensor,
                           const mindspore::Int64ImmPtr &axis_tensor, const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradExpandDims";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gExpandDims);
  auto grad_info = std::make_shared<pynative::OpGradInfo>(op_type, prim::kPrimExpandDims,
                                                          std::vector<ValuePtr>{input_x_tensor, axis_tensor},
                                                          output_value);
  pynative::PyNativeAlgo::PyBoost::DoGrad(grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradExpandDims";
}

void DoGradExpandDims(const mindspore::tensor::TensorPtr &input_x_tensor, const int64_t &axis,
                      const mindspore::tensor::TensorPtr &output_tensor) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::gExpandDims) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }
  bool require_grad = kernel::pyboost::OpRunStatus::Get().RequireGrad();

  auto output_value = pynative::AutoGradUtil::MakeOutput(require_grad, output_tensor, input_x_tensor);

  if (NeedAutoGrad()) {
    const auto &axis_tensor_value = PackToValue(axis);
    DoGradExpandDimsInner(input_x_tensor, axis_tensor_value, output_value);
  } else if (is_inplace_op) {
    pynative::PyNativeAlgo::PyBoost::BumpVersionAsync(output_tensor);
  }
}

void DoGradReshapeInner(const mindspore::tensor::TensorPtr &input_tensor, const mindspore::ValueTuplePtr &shape_tensor,
                        const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradReshape";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gReshape);
  auto grad_info = std::make_shared<pynative::OpGradInfo>(op_type, prim::kPrimReshape,
                                                          std::vector<ValuePtr>{input_tensor, shape_tensor},
                                                          output_value);
  pynative::PyNativeAlgo::PyBoost::DoGrad(grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradReshape";
}

void DoGradReshape(const mindspore::tensor::TensorPtr &input_tensor, const std::vector<int64_t> &shape,
                   const mindspore::tensor::TensorPtr &output_tensor) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::gReshape) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }
  bool require_grad = kernel::pyboost::OpRunStatus::Get().RequireGrad();

  auto output_value = pynative::AutoGradUtil::MakeOutput(require_grad, output_tensor, input_tensor);

  if (NeedAutoGrad()) {
    const auto &shape_tensor_value = PackToValue(shape);
    DoGradReshapeInner(input_tensor, shape_tensor_value, output_value);
  } else if (is_inplace_op) {
    pynative::PyNativeAlgo::PyBoost::BumpVersionAsync(output_tensor);
  }
}

${do_grad_op}

void OpsAutoGradImplRegister() {
  ${auto_grad_reg}
}
}  // namespace mindspore::pynative
