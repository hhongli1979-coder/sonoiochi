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
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include <memory>
#include "kernel/pyboost/py_boost_utils.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/auto_generate/matmul.h"
#include "kernel/pyboost/auto_generate/transpose.h"
#include "kernel/pyboost/auto_generate/add.h"
#include "kernel/pyboost/auto_generate/addmm.h"
#include "kernel/pyboost/auto_generate/view.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
ValueTuplePtr  GetTransposePerm(const TensorPtr &weight_tensor) {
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

ValueTuplePtr GetPerm(const TensorPtr &weight_tensor) {
  const auto &shape = weight_tensor->shape();
  if (shape.size() < 2) {
    static std::vector<ValuePtr> perm = {MakeValue(0)};
    static auto perm_tuple = std::make_shared<ValueTuple>(perm);
    return perm_tuple;
  } else if (shape.size() == 2) {
    static std::vector<ValuePtr> perm = {MakeValue(0), MakeValue(1)};
    static auto perm_tuple = std::make_shared<ValueTuple>(perm);
    return perm_tuple;
  } else {
    MS_LOG(EXCEPTION) << "Not support transpose dim > 2";
  }
}
}  // namespace

tensor::TensorPtr LinearAscendCustomize2(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor, const TensorPtr &weight_tensor, const std::optional<TensorPtr> &bias_tensor) {
  auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;
  auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
  transpose_op->set_primitive(prim::kPrimTranspose);
  auto bias_abstract = bias_tensor.has_value()? bias_tensor.value()->ToAbstract(): kNone->ToAbstract();
  op->set_input_abs({input_tensor->ToAbstract(), weight_tensor->ToAbstract(), bias_abstract});
  bool has_bias = bias_tensor.has_value();
  auto perm = GetPerm(weight_tensor);
  const auto &input_shape = input_tensor->shape();
  auto dim = input_shape.size();
  static auto alpha = std::make_shared<FP32Imm>(1.0);
  if (dim == kDim2 && has_bias) {
    auto addmm_op = CREATE_PYBOOST_OP(Addmm, device_name);
    addmm_op->set_primitive(prim::kPrimAddmm);
    auto output = addmm_op->Call(bias_tensor.value(), input_tensor, transpose_op->Call(weight_tensor, perm), alpha, alpha);
    op->set_output_abs(addmm_op->output_abs());
    op->SetOutput({output});
    MS_LOG(DEBUG) << "Launch end";
    return output;
  }

  auto matmul_op = CREATE_PYBOOST_OP(MatMul, device_name);
  matmul_op->set_primitive(prim::kPrimMatMul);
  auto output = matmul_op->Call(input_tensor, transpose_op->Call(weight_tensor, perm));
  if (bias_tensor.has_value()) {
    auto add_op = CREATE_PYBOOST_OP(Add, device_name);
    add_op->set_primitive(prim::kPrimAdd);
    output = add_op->Call(output, bias_tensor.value());
    op->set_output_abs(add_op->output_abs());
  } else {
    op->set_output_abs(matmul_op->output_abs());
  }
  op->SetOutput({output});
  MS_LOG(DEBUG) << "Launch end";
  return output;
}

tensor::TensorPtr LinearAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor, const TensorPtr &weight_tensor, const std::optional<TensorPtr> &bias_tensor) {
  auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;
  auto transpose_op = CREATE_PYBOOST_OP(Transpose, device_name);
  transpose_op->set_primitive(prim::kPrimTranspose);
  auto bias_abstract = bias_tensor.has_value()? bias_tensor.value()->ToAbstract(): kNone->ToAbstract();
  op->set_input_abs({input_tensor->ToAbstract(), weight_tensor->ToAbstract(), bias_abstract});
  bool has_bias = bias_tensor.has_value();
  auto perm = GetTransposePerm(weight_tensor);
  const auto &input_shape = input_tensor->shape();
  auto dim = input_shape.size();
  auto alpha = std::make_shared<FP32Imm>(1.0);
  if (dim == kDim2 && has_bias) {
    auto addmm_op = CREATE_PYBOOST_OP(Addmm, device_name);
    addmm_op->set_primitive(prim::kPrimAddmm);
    auto output = addmm_op->Call(bias_tensor.value(), input_tensor, transpose_op->Call(weight_tensor, perm), alpha, alpha);
    op->set_output_abs(addmm_op->output_abs());
    op->SetOutput({output});
    MS_LOG(DEBUG) << "Launch end";
    return output;
  }
  if (dim == kDim3 && has_bias && input_tensor->is_contiguous()) {
    auto addmm_op = CREATE_PYBOOST_OP(Addmm, device_name);
    addmm_op->set_primitive(prim::kPrimAddmm);
    auto view1_op = CREATE_PYBOOST_OP(View, device_name);
    view1_op->set_primitive(prim::kPrimView);
    std::vector<int64_t> view_shape_list{input_shape[0] * input_shape[1], input_shape[2]};
    auto view_shape = ConvertVectorToValueTuple(view_shape_list);
    auto result = addmm_op->Call(bias_tensor.value(), view1_op->Call(input_tensor, view_shape), transpose_op->Call(weight_tensor, perm), alpha, alpha);
    auto addmm_shape = result->shape();
    std::vector<int64_t> result_shape_list{input_shape[0], input_shape[1], addmm_shape[1]};
    auto reuslt_shape = ConvertVectorToValueTuple(result_shape_list);
    auto view2_op = CREATE_PYBOOST_OP(View, device_name);
    auto output = view2_op->Call(result, reuslt_shape);
    op->set_output_abs(view2_op->output_abs());
    op->SetOutput({output});
    MS_LOG(DEBUG) << "Launch end";
    return output;
  }
  auto matmul_op = CREATE_PYBOOST_OP(MatMul, device_name);
  matmul_op->set_primitive(prim::kPrimMatMul);
  auto output = matmul_op->Call(input_tensor, transpose_op->Call(weight_tensor, perm));
  if (bias_tensor.has_value()) {
    auto add_op = CREATE_PYBOOST_OP(Add, device_name);
    add_op->set_primitive(prim::kPrimAdd);
    output = add_op->Call(output, bias_tensor.value());
    op->set_output_abs(add_op->output_abs());
  } else {
    op->set_output_abs(matmul_op->output_abs());
  }
  op->SetOutput({output});
  MS_LOG(DEBUG) << "Launch end";
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
