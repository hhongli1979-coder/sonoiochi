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

#include "utils/ms_utils.h"
#include "mindspore/ops/kernel/functions/auto_grad_reg.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/transpose.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/addmm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reshape.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/view.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/matmul_ext.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/contiguous.h"
#include "mindspore/ops/kernel/functions/auto_grad_guard.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
inline const std::string &GetDeviceTarget() {
  return OpGlobalStatus::Get().device_target();
}

inline bool NeedAutoGrad() {
  return OpGlobalStatus::Get().RequireGrad();
}

tensor::BaseTensorPtr transpose(const tensor::BaseTensorPtr &input, const ValueTuplePtr &input_perm) {
  MS_LOG(DEBUG) << "In transpose function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Transpose, device_target);
  auto output = op->Call(input, input_perm);
  if (NeedAutoGrad()) {
    TransposeAutoGradReg::Get().auto_grad()(op, input, input_perm, output);
  }
  MS_LOG(DEBUG) << "Out transpose function";
  return output;
}

tensor::BaseTensorPtr addmm(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &mat1,
                            const tensor::BaseTensorPtr &mat2, const ScalarPtr &beta, const ScalarPtr &alpha) {
  MS_LOG(DEBUG) << "In addmm function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Addmm, device_target);
  auto output = op->Call(input, mat1, mat2, beta, alpha);
  if (NeedAutoGrad()) {
    AddmmAutoGradReg::Get().auto_grad()(op, input, mat1, mat2, beta, alpha, output);
  }
  MS_LOG(DEBUG) << "Out addmm function";
  return output;
}

tensor::BaseTensorPtr reshape(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
  MS_LOG(DEBUG) << "In reshape function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Reshape, device_target);
  auto output = op->Call(input_tensor, shape);
  if (NeedAutoGrad()) {
    ReshapeAutoGradReg::Get().auto_grad()(op, input_tensor, shape, output);
  }
  MS_LOG(DEBUG) << "Out reshape function";
  return output;
}

tensor::BaseTensorPtr view(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
  MS_LOG(DEBUG) << "In view function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(View, device_target);
  auto output = op->Call(input_tensor, shape);
  if (NeedAutoGrad()) {
    ViewAutoGradReg::Get().auto_grad()(op, input_tensor, shape, output);
  }
  MS_LOG(DEBUG) << "Out view function";
  return output;
}

tensor::BaseTensorPtr matmul_ext(const tensor::BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &mat2_tensor) {
  MS_LOG(DEBUG) << "In matmul_ext function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(MatMulExt, device_target);
  auto output = op->Call(input_tensor, mat2_tensor);
  if (NeedAutoGrad()) {
    MatMulExtAutoGradReg::Get().auto_grad()(op, input_tensor, mat2_tensor, output);
  }
  MS_LOG(DEBUG) << "Out matmul_ext function";
  return output;
}

tensor::BaseTensorPtr add(const tensor::BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &other_tensor) {
  MS_LOG(DEBUG) << "In add function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Add, device_target);
  auto output = op->Call(input_tensor, other_tensor);
  if (NeedAutoGrad()) {
    AddAutoGradReg::Get().auto_grad()(op, input_tensor, other_tensor, output);
  }
  MS_LOG(DEBUG) << "Out add function";
  return output;
}

tensor::BaseTensorPtr contiguous(const tensor::BaseTensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "In contiguous function";
  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Contiguous, device_target);
  auto output = op->Call(input_tensor);
  if (NeedAutoGrad()) {
    ContiguousAutoGradReg::Get().auto_grad()(op, input_tensor, output);
  }
  MS_LOG(DEBUG) << "Out contiguous function";
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
