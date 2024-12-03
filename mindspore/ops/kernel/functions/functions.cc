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

#include "mindspore/ops/kernel/functions/functions.h"

#include <string>
#include "utils/ms_utils.h"
#include "mindspore/ops/kernel/functions/auto_grad_reg.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/transpose.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/addmm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reshape.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/view.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/matmul_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/contiguous.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/dense.h"
#include "mindspore/ops/kernel/functions/auto_grad_guard.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"

namespace mindspore {
namespace kernel {
namespace pyboost_test {
inline const std::string &GetDeviceTarget() { return OpGlobalStatus::Get().device_target(); }

inline bool NeedAutoGrad() {
  MS_LOG(DEBUG) << "require grad " << OpGlobalStatus::Get().RequireGrad() << " splice grad "
                << OpGlobalStatus::Get().SpliceGrad();
  return OpGlobalStatus::Get().RequireGrad() && !OpGlobalStatus::Get().SpliceGrad();
}

tensor::BaseTensorPtr transpose(const tensor::BaseTensorPtr &input, const ValueTuplePtr &input_perm) {
  MS_LOG(DEBUG) << "In transpose function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimTranspose->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Transpose, device_target);
  auto output = op->Call(input, input_perm);
  if (NeedAutoGrad()) {
    static auto transpose_grad_func = AutoGradFactory::Get().GetGradFunction<TransposeGradFunc>(OpType::kTranspose);
    transpose_grad_func(op, input, input_perm, output);
  }
  MS_LOG(DEBUG) << "Out transpose function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr addmm(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &mat1,
                            const tensor::BaseTensorPtr &mat2, const ScalarPtr &beta, const ScalarPtr &alpha) {
  MS_LOG(DEBUG) << "In addmm function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimAddmm->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Addmm, device_target);
  auto output = op->Call(input, mat1, mat2, beta, alpha);
  if (NeedAutoGrad()) {
    static auto addmm_grad_func = AutoGradFactory::Get().GetGradFunction<AddmmGradFunc>(OpType::kAddmm);
    addmm_grad_func(op, input, mat1, mat2, beta, alpha, output);
  }
  MS_LOG(DEBUG) << "Out addmm function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr reshape(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
  MS_LOG(DEBUG) << "In reshape function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimReshape->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Reshape, device_target);
  auto output = op->Call(input_tensor, shape);
  if (NeedAutoGrad()) {
    static auto reshape_grad_func = AutoGradFactory::Get().GetGradFunction<ReshapeGradFunc>(OpType::kReshape);
    reshape_grad_func(op, input_tensor, shape, output);
  }
  MS_LOG(DEBUG) << "Out reshape function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr view(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
  MS_LOG(DEBUG) << "In view function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimView->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(View, device_target);
  auto output = op->Call(input_tensor, shape);
  if (NeedAutoGrad()) {
    static auto view_grad_func = AutoGradFactory::Get().GetGradFunction<ViewGradFunc>(OpType::kView);
    view_grad_func(op, input_tensor, shape, output);
  }
  MS_LOG(DEBUG) << "Out view function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr matmul_ext(const tensor::BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &mat2_tensor) {
  MS_LOG(DEBUG) << "In matmul_ext function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimMatMulExt->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(MatMulExt, device_target);
  auto output = op->Call(input_tensor, mat2_tensor);
  if (NeedAutoGrad()) {
    static auto matmul_ext_grad_func = AutoGradFactory::Get().GetGradFunction<MatMulExtGradFunc>(OpType::kMatMulExt);
    matmul_ext_grad_func(op, input_tensor, mat2_tensor, output);
  }
  MS_LOG(DEBUG) << "Out matmul_ext function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr add(const tensor::BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &other_tensor) {
  MS_LOG(DEBUG) << "In add function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimAdd->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Add, device_target);
  auto output = op->Call(input_tensor, other_tensor);
  if (NeedAutoGrad()) {
    static auto add_grad_func = AutoGradFactory::Get().GetGradFunction<AddGradFunc>(OpType::kAdd);
    add_grad_func(op, input_tensor, other_tensor, output);
  }
  MS_LOG(DEBUG) << "Out add function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr contiguous(const tensor::BaseTensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "In contiguous function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimContiguous->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Contiguous, device_target);
  auto output = op->Call(input_tensor);
  if (NeedAutoGrad()) {
    static auto contiguous_grad_func = AutoGradFactory::Get().GetGradFunction<ContiguousGradFunc>(OpType::kContiguous);
    contiguous_grad_func(op, input_tensor, output);
  }
  MS_LOG(DEBUG) << "Out contiguous function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

tensor::BaseTensorPtr dense(const tensor::BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &weight_tensor,
                            const std::optional<tensor::BaseTensorPtr> &bias_tensor) {
  MS_LOG(DEBUG) << "In dense function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrimDense->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Dense, device_target);
  auto output = op->Call(input_tensor, weight_tensor, bias_tensor);

  if (NeedAutoGrad()) {
    static auto dense_grad_func = AutoGradFactory::Get().GetGradFunction<DenseGradFunc>(OpType::kDense);
    dense_grad_func(op, input_tensor, weight_tensor, bias_tensor, output);
  }
  MS_LOG(DEBUG) << "Out dense function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
