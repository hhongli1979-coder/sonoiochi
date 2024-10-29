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

#include "kernel/ascend/pyboost/dvm.h"
#include <memory>
#include <unordered_set>

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
bool IsSupportType(const TypeId &type) {
  switch (type) {
    case kNumberTypeBool:
    case kNumberTypeFloat16:
    case kNumberTypeFloat32:
    case kNumberTypeInt32:
    case kNumberTypeBFloat16:
      return true;
    default:
      return false;
  }
}

bool InputCheck(const BaseTensorPtr &x) { return x->is_contiguous() && IsSupportType(x->data_type()); }

inline DvmKernelAscend *GetKernel(const DeviceContext *device_context, size_t stream_id) {
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get());
  if (!k->SetContextAndStream(device_context, stream_id)) {
    MS_LOG(WARNING) << "DvmKernelFlush";
    DvmKernelFlush();
    // must switch to a new kernel
    k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get());
    (void)k->SetContextAndStream(device_context, stream_id);
  }
  return k;
}

void UnaryCall(const OpRunnerPtr &op, const BaseTensorPtr &input, std::vector<tensor::BaseTensorPtr> *outputs,
               dvm::UnaryOpType op_type) {
  op->ProfileMemoryInfo();
  auto device_context = op->device_context();
  auto stream_id = op->stream_id();
  // invoke this function before calling DvmKernelAscend::Input which needs DeviceAddress
  PyBoostUtils::PrepareOpInputs(device_context, stream_id, input);
  auto k = GetKernel(device_context, stream_id);
  auto obj = k->kernel_.Unary(op_type, k->Input(input));
  outputs->push_back(std::make_shared<tensor::BaseTensor>(input->data_type(), input->shape()));
  (*outputs)[0]->set_need_pipeline_sync(true);
  // invoke this function before calling DvmKernelAscend::Output which needs DeviceAddress
  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, *outputs);
  k->Output((*outputs)[0], obj);
  op->CreateOutputSimpleInfoForView();
}

void BinaryCall(const OpRunnerPtr &op, const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor,
                std::vector<tensor::BaseTensorPtr> *outputs, dvm::BinaryOpType op_type) {
  op->ProfileMemoryInfo();
  auto device_context = op->device_context();
  auto stream_id = op->stream_id();
  PyBoostUtils::PrepareOpInputs(device_context, stream_id, input_tensor, other_tensor);
  auto k = GetKernel(device_context, stream_id);
  auto obj = k->kernel_.Binary(op_type, k->Input(input_tensor), k->Input(other_tensor));
  outputs->push_back(std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), k->GetShape(obj)));
  (*outputs)[0]->set_need_pipeline_sync(true);
  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, *outputs);
  k->Output((*outputs)[0], obj);
  op->CreateOutputSimpleInfoForView();
}
}  // namespace

tensor::BaseTensorPtr CastAscendDvm::Call(const BaseTensorPtr &input_tensor, const Int64ImmPtr &dtype) {
  auto dst_type = static_cast<TypeId>(GetValue<int64_t>(dtype));
  if (!InputCheck(input_tensor) || !IsSupportType(dst_type)) {
    return CastAscend::Call(input_tensor, dtype);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto src_obj = k->Input(input_tensor);
  auto dst_dtype = k->TransType(dst_type);
  if (dst_dtype == dvm::DType::kBFloat16) {
    dst_dtype = dvm::DType::kFloat32;
  }
  auto obj = k->kernel_.Cast(src_obj, dst_dtype);
  auto output_tensor = std::make_shared<tensor::BaseTensor>(dst_type, input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Cast);

tensor::BaseTensorPtr AbsAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return AbsAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), input_tensor, &outputs_, dvm::UnaryOpType::kAbs);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Abs);

tensor::BaseTensorPtr NegAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return NegAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), -1.0f);
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Neg);

tensor::BaseTensorPtr ExpAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return ExpAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), input_tensor, &outputs_, dvm::UnaryOpType::kExp);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Exp);

tensor::BaseTensorPtr SqrtAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return SqrtAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kSqrt);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sqrt);

tensor::BaseTensorPtr AddAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return AddAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kAdd);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Add);

tensor::BaseTensorPtr MulAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MulAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kMul);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Mul);

tensor::BaseTensorPtr SubAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return SubAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kSub);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sub);

tensor::BaseTensorPtr DivAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return DivAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kDiv);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_[0];
}
MS_REG_PYBOOST_DVM_OP(Ascend, Div);

tensor::BaseTensorPtr SigmoidAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return SigmoidAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), -1.0f);
  auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
  auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
  auto obj = k->kernel_.Unary(dvm::UnaryOpType::kReciprocal, add_exp);
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sigmoid);

tensor::BaseTensorPtr SigmoidGradAscendDvm::Call(const BaseTensorPtr &y_tensor, const BaseTensorPtr &dy_tensor) {
  if (!InputCheck(y_tensor) || !InputCheck(dy_tensor)) {
    return SigmoidGradAscend::Call(y_tensor, dy_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, y_tensor, dy_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto y_obj = k->Input(y_tensor);
  auto one_sub_y = k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f, y_obj);
  auto y_mul_dy = k->kernel_.Binary(dvm::BinaryOpType::kMul, y_obj, k->Input(dy_tensor));
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, one_sub_y, y_mul_dy);
  auto output_tensor = std::make_shared<tensor::BaseTensor>(y_tensor->data_type(), y_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, SigmoidGrad);

tensor::BaseTensorPtr SiLUAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return SiLUAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto input_obj = k->Input(input_tensor);
  auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, input_obj, -1.0f);
  auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
  auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kDiv, input_obj, add_exp);
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, SiLU);

tensor::BaseTensorPtr SiLUGradAscendDvm::Call(const BaseTensorPtr &dout_tensor, const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor) || !InputCheck(dout_tensor)) {
    return SiLUGradAscend::Call(dout_tensor, x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, dout_tensor, x_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto x_obj = k->Input(x_tensor);
  auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_obj, -1.0f);
  auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
  auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
  auto sigmod = k->kernel_.Unary(dvm::UnaryOpType::kReciprocal, add_exp);
  auto out = k->kernel_.Binary(dvm::BinaryOpType::kDiv, x_obj, add_exp);
  auto sigmod_out0 = k->kernel_.Binary(dvm::BinaryOpType::kAdd, sigmod, out);
  auto sigmod_out1 = k->kernel_.Binary(dvm::BinaryOpType::kMul, sigmod, out);
  auto sub_res = k->kernel_.Binary(dvm::BinaryOpType::kSub, sigmod_out0, sigmod_out1);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, sub_res, k->Input(dout_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(x_tensor->data_type(), x_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, SiLUGrad);

tensor::BaseTensorPtr GeLUAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return GeLUAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto x_obj = k->Input(input_tensor);
  auto input_dtype = k->kernel_.GetDType(x_obj);

  // Constants used in the GeLU approximation
  constexpr float csv_value = 0.044715f;
  constexpr float csv_value_sqrt_eight_div_pi = -1.5957691216057308f;
  x_obj = k->kernel_.Cast(x_obj, dvm::DType::kFloat32);

  // Compute x^2
  auto x_squared = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_obj, x_obj);
  // Compute x^3
  auto x_cubed = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_squared, x_obj);
  // mul_1 = x_cubed * csv_value
  auto mul_1 = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_cubed, csv_value);
  // tanh_res = x_obj + mul_1
  auto tanh_res = k->kernel_.Binary(dvm::BinaryOpType::kAdd, x_obj, mul_1);
  // y = tanh_res * csv_value_sqrt_eight_div_pi
  auto y = k->kernel_.Binary(dvm::BinaryOpType::kMul, tanh_res, csv_value_sqrt_eight_div_pi);
  // exp_0 = exp(y)
  auto exp_0 = k->kernel_.Unary(dvm::UnaryOpType::kExp, y);
  // add_0 = exp_0 + 1
  auto add_0 = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_0, 1.0f);
  // result = x_obj / add_0
  auto result = k->kernel_.Binary(dvm::BinaryOpType::kDiv, x_obj, add_0);

  result = k->kernel_.Cast(result, input_dtype);

  // Prepare output tensor
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, result);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, GeLU);

tensor::BaseTensorPtr GeLUGradAscendDvm::Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor,
                                              const BaseTensorPtr &y_tensor) {
  if (!InputCheck(dy_tensor) || !InputCheck(x_tensor)) {
    return GeLUGradAscend::Call(dy_tensor, x_tensor, y_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, dy_tensor, x_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto dy_obj = k->Input(dy_tensor);
  auto x_obj = k->Input(x_tensor);
  auto input_dtype = k->kernel_.GetDType(x_obj);

  // Constants used in the GeLU gradient computation
  constexpr float cs_value = 0.044715f;
  constexpr float cs_sqrt_two_div_pi = 0.7978845608028564f;  // sqrt(2 / π)
  constexpr float cs_value_tri = 0.134145f;                  // cs_value * 3
  x_obj = k->kernel_.Cast(x_obj, dvm::DType::kFloat32);
  dy_obj = k->kernel_.Cast(dy_obj, dvm::DType::kFloat32);
  // Compute x^2
  auto x_squared = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_obj, x_obj);
  // Compute x^3
  auto x_cubed = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_squared, x_obj);
  // Calculate mul_right
  auto mul_double_mul_tri = k->kernel_.Binary(dvm::BinaryOpType::kMul, cs_value_tri, x_squared);
  auto mul_add_one = k->kernel_.Binary(dvm::BinaryOpType::kAdd, 1.0f, mul_double_mul_tri);
  auto mul_right = k->kernel_.Binary(dvm::BinaryOpType::kMul, cs_sqrt_two_div_pi, mul_add_one);
  // Calculate tanh_para
  auto mul_triple_mul_csvalue = k->kernel_.Binary(dvm::BinaryOpType::kMul, cs_value, x_cubed);
  auto mul_add_x = k->kernel_.Binary(dvm::BinaryOpType::kAdd, x_obj, mul_triple_mul_csvalue);
  auto tanh_para = k->kernel_.Binary(dvm::BinaryOpType::kMul, cs_sqrt_two_div_pi, mul_add_x);
  // Compute tanh_res = tanh(tanh_para)
  auto Tanh = [&k](const auto &input) {
    // Implement tanh(x) = 1 - 2 / (e^{2x} + 1)
    auto two_input = k->kernel_.Binary(dvm::BinaryOpType::kMul, input, 2.0f);
    auto exp_two_input = k->kernel_.Unary(dvm::UnaryOpType::kExp, two_input);
    auto denom = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_two_input, 1.0f);
    auto two_div_denom = k->kernel_.Binary(dvm::BinaryOpType::kDiv, 2.0f, denom);
    return k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f, two_div_denom);
  };
  auto tanh_res = Tanh(tanh_para);
  // Compute 0.5 * (1.0 + tanh_res)
  auto tanh_res_add_one = k->kernel_.Binary(dvm::BinaryOpType::kAdd, 1.0f, tanh_res);
  auto half_mul_tanh_res_add_one = k->kernel_.Binary(dvm::BinaryOpType::kMul, 0.5f, tanh_res_add_one);
  // Compute 1.0 - tanh_res^2
  auto tanh_res_squared = k->kernel_.Binary(dvm::BinaryOpType::kMul, tanh_res, tanh_res);
  auto one_sub_tanh_res_squared = k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f, tanh_res_squared);
  // Compute 0.5 * x_obj * (1 - tanh_res^2)
  auto half_mul_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, 0.5f, x_obj);
  auto mul_tmp = k->kernel_.Binary(dvm::BinaryOpType::kMul, half_mul_x, one_sub_tanh_res_squared);
  // Compute mul_final = mul_tmp * mul_right
  auto mul_final = k->kernel_.Binary(dvm::BinaryOpType::kMul, mul_tmp, mul_right);
  // Compute result_tmp = half_mul_tanh_res_add_one + mul_final
  auto result_tmp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, half_mul_tanh_res_add_one, mul_final);
  // Compute result = dy_obj * result_tmp
  auto result = k->kernel_.Binary(dvm::BinaryOpType::kMul, dy_obj, result_tmp);

  result = k->kernel_.Cast(result, input_dtype);

  // Prepare output tensor
  auto output_tensor = std::make_shared<tensor::BaseTensor>(x_tensor->data_type(), x_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, result);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, GeLUGrad);

tensor::BaseTensorPtr SumExtAscendDvm::Call(const BaseTensorPtr &input_tensor, const std::optional<ValueTuplePtr> &dim,
                                            const BoolImmPtr &keepdim, const std::optional<Int64ImmPtr> &dtype) {
  auto dst_type = dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : kMetaTypeNone;
  if (!InputCheck(input_tensor) || (dst_type != kMetaTypeNone && !IsSupportType(dst_type))) {
    return SumExtAscend::Call(input_tensor, dim, keepdim, dtype);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto input_obj = k->Input(input_tensor);
  auto input_type = k->kernel_.GetDType(input_obj);
  if (input_type != dvm::DType::kFloat32) {
    input_obj = k->kernel_.Cast(input_obj, dvm::DType::kFloat32);
  }
  ShapeVector dim_value;
  if (dim.has_value()) {
    auto dim_data = dim.value()->value();
    dim_value.reserve(dim_data.size());
    for (const auto &dim_item : dim_data) {
      dim_value.push_back(dim_item->cast<Int64ImmPtr>()->value());
    }
  }
  reduce_dim_ = std::make_shared<dvm::ShapeRef>(dim_value);
  auto reduce_obj = k->kernel_.Reduce(dvm::ReduceOpType::kSum, input_obj, reduce_dim_.get(), keepdim->value());
  auto output_type = input_tensor->data_type();
  auto dst_dtype = input_type;
  if (dst_type != kMetaTypeNone) {
    dst_dtype = k->TransType(dst_type);
    output_type = dst_type;
  }
  if (dst_dtype == dvm::DType::kBFloat16) {
    dst_dtype = dvm::DType::kFloat32;
  }
  reduce_obj = k->kernel_.Cast(reduce_obj, dst_dtype);
  auto output_tensor = std::make_shared<tensor::BaseTensor>(output_type, k->GetShape(reduce_obj));
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, reduce_obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, SumExt);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
