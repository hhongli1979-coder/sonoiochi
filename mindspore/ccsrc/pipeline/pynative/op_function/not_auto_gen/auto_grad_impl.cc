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

namespace mindspore::pynative {
AsyncStatus GetAsyncStatuc() { return {}; }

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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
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
  output->set_auto_grad_meta_data(std::make_shared<AutoGradMetaData>(
    PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index(), InputType::kOpOutput));
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatuc());
  MS_LOG(DEBUG) << "Out DoGradContiguous";
}

class TransposeAutoGradImplRegister {
 public:
  TransposeAutoGradImplRegister() {
    kernel::pyboost::TransposeAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input, const ValueTuplePtr &input_perm,
         const tensor::BaseTensorPtr &output) { DoGradTranspose(op, input, input_perm, output); });
  }
};

class AddmmAutoGradImplRegister {
 public:
  AddmmAutoGradImplRegister() {
    kernel::pyboost::AddmmAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &mat1,
         const tensor::BaseTensorPtr &mat2, const ScalarPtr &beta, const ScalarPtr &alpha,
         const tensor::BaseTensorPtr &output) { DoGradAddmm(op, input, mat1, mat2, beta, alpha, output); });
  }
};

class ReshapeAutoGradImplRegister {
 public:
  ReshapeAutoGradImplRegister() {
    kernel::pyboost::ReshapeAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape,
         const tensor::BaseTensorPtr &output) { DoGradReshape(op, input_tensor, shape, output); });
  }
};

class ViewAutoGradImplRegister {
 public:
  ViewAutoGradImplRegister() {
    kernel::pyboost::ViewAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape,
         const tensor::BaseTensorPtr &output) { DoGradView(op, input_tensor, shape, output); });
  }
};

class MatMulExtAutoGradImplRegister {
 public:
  MatMulExtAutoGradImplRegister() {
    kernel::pyboost::MatMulExtAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const BaseTensorPtr &input_tensor, const BaseTensorPtr &mat2_tensor,
         const tensor::BaseTensorPtr &output) { DoGradMatMulExt(op, input_tensor, mat2_tensor, output); });
  }
};

class AddAutoGradImplRegister {
 public:
  AddAutoGradImplRegister() {
    kernel::pyboost::AddAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor,
         const tensor::BaseTensorPtr &output) { DoGradAdd(op, input_tensor, other_tensor, output); });
  }
};

class ContiguousAutoGradImplRegister {
 public:
  ContiguousAutoGradImplRegister() {
    kernel::pyboost::ContiguousAutoGradReg::Get().Register(
      [](const kernel::pyboost::OpPtr &op, const BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &output) {
        DoGradContiguous(op, input_tensor, output);
      });
  }
};

static TransposeAutoGradImplRegister transpose_register;
static AddmmAutoGradImplRegister addmm_register;
static ReshapeAutoGradImplRegister reshape_register;
static ViewAutoGradImplRegister view_register;
static MatMulExtAutoGradImplRegister mat_mul_ext_register;
static AddAutoGradImplRegister add_register;
static ContiguousAutoGradImplRegister contiguous_register;
}  // namespace mindspore::pynative
