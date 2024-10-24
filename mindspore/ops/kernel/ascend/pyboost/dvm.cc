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

DvmKernelAscend *GetKernel(const DeviceContext *device_context, size_t stream_id) {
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
  dvm::NDObject *obj;
  if (dst_dtype == dvm::DType::kBFloat16) {
    dst_dtype = dvm::DType::kFloat32;
    obj = k->kernel_.GetDType(src_obj) == dst_dtype ? src_obj : k->kernel_.Cast(src_obj, dst_dtype);
  } else {
    obj = k->kernel_.Cast(src_obj, dst_dtype);
  }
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
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Unary(dvm::UnaryOpType::kAbs, k->Input(input_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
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
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Unary(dvm::UnaryOpType::kExp, k->Input(input_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), input_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Exp);

tensor::BaseTensorPtr SqrtAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return SqrtAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, x_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Unary(dvm::UnaryOpType::kSqrt, k->Input(x_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(x_tensor->data_type(), x_tensor->shape());
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sqrt);

tensor::BaseTensorPtr AddAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return AddAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor, other_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kAdd, k->Input(input_tensor), k->Input(other_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), k->GetShape(obj));
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Add);

tensor::BaseTensorPtr MulAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MulAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor, other_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), k->Input(other_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), k->GetShape(obj));
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Mul);

tensor::BaseTensorPtr SubAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return SubAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor, other_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kSub, k->Input(input_tensor), k->Input(other_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), k->GetShape(obj));
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sub);

tensor::BaseTensorPtr DivAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return DivAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input_tensor, other_tensor);
  auto k = GetKernel(device_context_, stream_id_);
  auto obj = k->kernel_.Binary(dvm::BinaryOpType::kDiv, k->Input(input_tensor), k->Input(other_tensor));
  auto output_tensor = std::make_shared<tensor::BaseTensor>(input_tensor->data_type(), k->GetShape(obj));
  output_tensor->set_need_pipeline_sync(true);
  outputs_.push_back(output_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);
  k->Output(output_tensor, obj);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end";
  return output_tensor;
}
MS_REG_PYBOOST_DVM_OP(Ascend, Div);

tensor::BaseTensorPtr SigmoidAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  // MS_LOG(DEBUG) << TypeIdToString(input_tensor->data_type());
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
  if (dst_type != kMetaTypeNone) {
    reduce_obj = k->kernel_.Cast(reduce_obj, k->TransType(dst_type));
    output_type = dst_type;
  } else if (input_type != dvm::DType::kFloat32) {
    reduce_obj = k->kernel_.Cast(reduce_obj, input_type);
  }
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
