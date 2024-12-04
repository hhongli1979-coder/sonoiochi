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

#include "mindspore/ops/kernel/functions/auto_grad_reg.h"
#include "pipeline/pynative/pynative_utils.h"
#include "mindspore/ops/kernel/common/pyboost/op_runner.h"
#include "mindspore/ops/kernel/functions/auto_grad_guard.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"

namespace mindspore::pynative {
AsyncStatus GetAsyncStatuc() {
  const auto &op_status = kernel::pyboost::OpGlobalStatus::Get().op_status();
  AsyncStatus status = {
    op_status.disable_mix_precision,
    op_status.is_jit_compiling,
    op_status.custom_bprop_cell_count,
  };
  return status;
}

void DoGradTranspose(const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input,
                     const ValueTuplePtr &input_perm, const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradTranspose";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimTranspose;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input, input_perm};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradTranspose";
}

void DoGradAddmm(const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input,
                 const tensor::BaseTensorPtr &mat1, const tensor::BaseTensorPtr &mat2, const ScalarPtr &beta,
                 const ScalarPtr &alpha, const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradAddmm";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimAddmm;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input, mat1, mat2, beta, alpha};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradAddmm";
}

void DoGradReshape(const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input_tensor,
                   const ValueTuplePtr &shape, const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradReshape";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimReshape;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input_tensor, shape};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradReshape";
}

void DoGradView(const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape,
                const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradView";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimView;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input_tensor, shape};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradView";
}

void DoGradMatMulExt(const kernel::pyboost::OpPtr &op, const BaseTensorPtr &input_tensor,
                     const BaseTensorPtr &mat2_tensor, const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradMatMulExt";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimMatMulExt;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input_tensor, mat2_tensor};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradMatMulExt";
}

void DoGradAdd(const kernel::pyboost::OpPtr &op, const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor,
               const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradAdd";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimAdd;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input_tensor, other_tensor};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradAdd";
}

void DoGradContiguous(const kernel::pyboost::OpPtr &op, const BaseTensorPtr &input_tensor,
                      const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradContiguous";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimContiguous;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input_tensor};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradContiguous";
}

void DoGradDense(const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input_tensor,
                 const tensor::BaseTensorPtr &weight_tensor, const std::optional<tensor::BaseTensorPtr> &bias_tensor,
                 const tensor::BaseTensorPtr &output) {
  MS_LOG(DEBUG) << "In DoGradDense";
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrimDense;
  grad_info->output_value_simple_info = op->output_value_simple_info();
  MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
  grad_info->output_value_simple_info->is_tuple_output_ = false;
  grad_info->input_value = {input_tensor, weight_tensor, PyNativeAlgo::PyBoost::OptionalToValue(bias_tensor)};
  grad_info->out_value = output;
  output->set_auto_grad_meta_data(std::make_shared<autograd::AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradDense";
}

MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kTranspose, DoGradTranspose);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kAddmm, DoGradAddmm);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kReshape, DoGradReshape);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kView, DoGradView);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kMatMulExt, DoGradMatMulExt);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kAdd, DoGradAdd);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kContiguous, DoGradContiguous);
MS_AUTO_GRAD_REG(kernel::pyboost::OpType::kDense, DoGradDense);
}  // namespace mindspore::pynative
