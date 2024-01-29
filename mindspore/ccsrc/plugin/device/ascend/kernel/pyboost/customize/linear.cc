/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/pyboost/customize/linear.h"
#include <memory>
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/auto_generate/matmul_ext.h"
#include "kernel/pyboost/auto_generate/transpose.h"
#include "kernel/pyboost/auto_generate/add_ext.h"
#include "kernel/pyboost/auto_generate/addmm.h"
#include "kernel/pyboost/auto_generate/contiguous.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
ValueTuplePtr GetTransposePerm(const TensorPtr &weight_tensor) {
  const auto &shape = weight_tensor->shape();
  int64_t size = shape.size();
  std::vector<ValuePtr> perm(size);
  if (size < 2) {
    perm[0] = MakeValue(0);
    return std::make_shared<ValueTuple>(perm);
  }
  perm[size - 1] = MakeValue(size - 2);
  perm[size - 2] = MakeValue(size - 1);
  for (int64_t i = 0; i < size - 2; ++i) {
    perm[i] = MakeValue(i);
  }
  return std::make_shared<ValueTuple>(perm);
}
}  // namespace

tensor::TensorPtr LinearAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                                        const TensorPtr &weight_tensor, const std::optional<TensorPtr> &bias_tensor) {
  auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;
  auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
  transpose_op->set_primitive(prim::kPrimTranspose);
  auto contiguous_op = CREATE_PYBOOST_OP(Contiguous, device_name);
  contiguous_op->set_primitive(prim::kPrimContiguous);
  auto contiguous_1_op = CREATE_PYBOOST_OP(Contiguous, device_name);
  contiguous_1_op->set_primitive(prim::kPrimContiguous);
  auto contiguous_2_op = CREATE_PYBOOST_OP(Contiguous, device_name);
  contiguous_2_op->set_primitive(prim::kPrimContiguous);
  auto bias_abstract = bias_tensor.has_value() ? bias_tensor.value()->ToAbstract() : kNone->ToAbstract();
  op->set_input_abs({input_tensor->ToAbstract(), weight_tensor->ToAbstract(), bias_abstract});
  bool has_bias = bias_tensor.has_value();
  auto perm = GetTransposePerm(weight_tensor);
  const auto &input_shape = input_tensor->shape();
  auto dim = input_shape.size();
  auto alpha = std::make_shared<FP32Imm>(1.0);
  if (dim == kDim2 && has_bias) {
    auto addmm_op = CREATE_PYBOOST_OP(Addmm, device_name);
    addmm_op->set_primitive(prim::kPrimAddmm);
    auto output = addmm_op->Call(bias_tensor.value(), input_tensor,
                                 contiguous_op->Call(transpose_op->Call(weight_tensor, perm)), alpha, alpha);
    op->set_output_abs(addmm_op->output_abs());
    op->set_outputs({output});
    MS_LOG(DEBUG) << "Launch end";
    return output;
  }
  auto matmul_op = CREATE_PYBOOST_OP(MatMulExt, device_name);
  matmul_op->set_primitive(prim::kPrimMatMulExt);

  auto output = matmul_op->Call(input_tensor, contiguous_op->Call(transpose_op->Call(weight_tensor, perm)));

  if (bias_tensor.has_value()) {
    auto add_op = CREATE_PYBOOST_OP(AddExt, device_name);
    add_op->set_primitive(prim::kPrimAddExt);
    output = add_op->Call(output, bias_tensor.value(), alpha);
    op->set_output_abs(add_op->output_abs());
  } else {
    op->set_output_abs(matmul_op->output_abs());
  }
  op->set_outputs({output});
  MS_LOG(DEBUG) << "Launch end";
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
