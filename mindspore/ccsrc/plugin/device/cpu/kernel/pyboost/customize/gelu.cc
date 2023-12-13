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

#include <string>
#include <memory>
#include "ops/auto_generate/gen_ops_primitive.h"
#include "plugin/device/cpu/kernel/pyboost/customize/gelu.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/div.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/erf.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/mul.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/add.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/sinh.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/cosh.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/pow.h"
#include "plugin/device/cpu/kernel/pyboost/auto_generate/sqrt.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {

#define M_SQRT2 1.41421356237309504880 /* sqrt(2) */
#define M_2_PI 0.63661977236758134308  /* 2/pi */

OpPtr GeLuCPUCallNone(const device::DeviceContext *device_context, const TensorPtr &x_tensor) {
  const auto &add = CREATE_PYBOOST_OP(Add, device_context->device_context_key_.device_name_);
  add->set_primitive(prim::kPrimAdd);
  const auto &div = CREATE_PYBOOST_OP(Div, device_context->device_context_key_.device_name_);
  div->set_primitive(prim::kPrimDiv);
  const auto &erf = CREATE_PYBOOST_OP(Erf, device_context->device_context_key_.device_name_);
  erf->set_primitive(prim::kPrimErf);
  const auto &mul_a = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_a->set_primitive(prim::kPrimMul);
  const auto &mul_b = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_b->set_primitive(prim::kPrimMul);

  auto sqrt2_tensor = std::make_shared<tensor::Tensor>(M_SQRT2, x_tensor->Dtype());
  auto one_tensor = std::make_shared<tensor::Tensor>(1, x_tensor->Dtype());
  auto half_tensor = std::make_shared<tensor::Tensor>(0.5, x_tensor->Dtype());
  const auto &temp = add->Call(erf->Call(div->Call(x_tensor, sqrt2_tensor)), one_tensor);
  mul_b->Call(mul_a->Call(x_tensor, temp), half_tensor);
  return mul_b;
}

OpPtr GeLuCPUCallTanh(const device::DeviceContext *device_context, const TensorPtr &x_tensor) {
  const auto &add_a = CREATE_PYBOOST_OP(Add, device_context->device_context_key_.device_name_);
  add_a->set_primitive(prim::kPrimAdd);
  const auto &add_b = CREATE_PYBOOST_OP(Add, device_context->device_context_key_.device_name_);
  add_b->set_primitive(prim::kPrimAdd);
  const auto &sinh = CREATE_PYBOOST_OP(Sinh, device_context->device_context_key_.device_name_);
  sinh->set_primitive(prim::kPrimSinh);
  const auto &cosh = CREATE_PYBOOST_OP(Cosh, device_context->device_context_key_.device_name_);
  cosh->set_primitive(prim::kPrimCosh);
  const auto &sqrt = CREATE_PYBOOST_OP(Sqrt, device_context->device_context_key_.device_name_);
  sqrt->set_primitive(prim::kPrimSqrt);
  const auto &pow = CREATE_PYBOOST_OP(Pow, device_context->device_context_key_.device_name_);
  pow->set_primitive(prim::kPrimPow);
  const auto &div = CREATE_PYBOOST_OP(Div, device_context->device_context_key_.device_name_);
  div->set_primitive(prim::kPrimDiv);
  const auto &mul_a = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_a->set_primitive(prim::kPrimMul);
  const auto &mul_b = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_b->set_primitive(prim::kPrimMul);
  const auto &mul_c = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_c->set_primitive(prim::kPrimMul);
  const auto &mul_d = CREATE_PYBOOST_OP(Mul, device_context->device_context_key_.device_name_);
  mul_d->set_primitive(prim::kPrimMul);

  auto m_2_pi_tensor = std::make_shared<tensor::Tensor>(M_2_PI, x_tensor->Dtype());
  auto one_tensor = std::make_shared<tensor::Tensor>(1, x_tensor->Dtype());
  auto three_tensor = std::make_shared<tensor::Tensor>(3, x_tensor->Dtype());
  auto half_tensor = std::make_shared<tensor::Tensor>(0.5, x_tensor->Dtype());
  auto factor = std::make_shared<tensor::Tensor>(0.044715, x_tensor->Dtype());
  const auto &sqrt_m_2_pi_tensor = sqrt->Call(m_2_pi_tensor);
  const auto &temp1 = pow->Call(x_tensor, three_tensor);
  const auto &temp2 = mul_a->Call(temp1, factor);
  const auto &temp3 = add_a->Call(temp2, x_tensor);
  const auto &temp4 = mul_b->Call(temp3, sqrt_m_2_pi_tensor);
  const auto &temp5 = div->Call(sinh->Call(temp4), cosh->Call(temp4));
  const auto &temp6 = add_b->Call(temp5, one_tensor);
  const auto &temp7 = mul_c->Call(temp6, x_tensor);
  mul_d->Call(temp7, half_tensor);
  return mul_d;
}
}  // namespace

void GeLuCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor, const StringImmPtr &approximate) {
  MS_LOG(DEBUG) << "Call start";
  // Convert ValuePtr to c++ scalar
  auto approximate_imm = GetValue<string>(approximate);

  auto device_context = op->device_context();
  if (approximate_imm == "tanh") {
    const auto &output = GeLuCPUCallTanh(device_context, x_tensor);
    op->set_input_abs({x_tensor->ToAbstract(), approximate->ToAbstract()});
    op->set_output_abs(output->output_abs());
    op->set_outputs(output->outputs());
    MS_LOG(DEBUG) << "Launch end" << approximate_imm;
  } else {
    const auto &output = GeLuCPUCallNone(device_context, x_tensor);
    op->set_input_abs({x_tensor->ToAbstract(), approximate->ToAbstract()});
    op->set_output_abs(output->output_abs());
    op->set_outputs(output->outputs());
    MS_LOG(DEBUG) << "Launch end" << approximate_imm;
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
