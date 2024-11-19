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

#include "mindspore/ops/kernel/functions/auto_grad_reg.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/transpose.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/addmm.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/reshape.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/view.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/add.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::string GetDeviceTarget() { return "Ascend"; }

bool NeedAutoGrad() { return true; }

tensor::BaseTensorPtr transpose(const tensor::BaseTensorPtr &input, const ValueTuplePtr &input_perm) {
  auto device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Transpose, device_target);
  auto output = op->Call(input, input_perm);
  if (NeedAutoGrad()) {
    TransposeAutoGradReg::auto_grad()(op, input, input_perm, output);
  }
  return output;
}

tensor::BaseTensorPtr addmm(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &mat1,
                            const tensor::BaseTensorPtr &mat2, const ScalarPtr &beta, const ScalarPtr &alpha) {
  auto device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Addmm, device_target);
  auto output = op->Call(input, mat1, mat2, beta, alpha);
  if (NeedAutoGrad()) {
    AddmmAutoGradReg::auto_grad()(op, input, mat1, mat2, beta, alpha, output);
  }
  return output;
}

tensor::BaseTensorPtr reshape(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
  auto device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Reshape, device_target);
  auto output = op->Call(input_tensor, shape);
  if (NeedAutoGrad()) {
    ReshapeAutoGradReg::auto_grad()(op, input_tensor, shape, output);
  }
  return output;
}

tensor::BaseTensorPtr view(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape) {
  auto device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(View, device_target);
  auto output = op->Call(input_tensor, shape);
  if (NeedAutoGrad()) {
    ViewAutoGradReg::auto_grad()(op, input_tensor, shape, output);
  }
  return output;
}

tensor::BaseTensorPtr add(const tensor::BaseTensorPtr &input_tensor, const tensor::BaseTensorPtr &other_tensor) {
  auto device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(Add, device_target);
  auto output = op->Call(input_tensor, other_tensor);
  if (NeedAutoGrad()) {
    AddAutoGradReg::auto_grad()(op, input_tensor, other_tensor, output);
  }
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
