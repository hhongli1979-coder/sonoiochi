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
#include <vector>
#include <unordered_set>
#include "base/bfloat16.h"
#include "infer/ops_func_impl/tile.h"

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

template <typename T>
std::pair<bool, T> GetScalarValue(const ScalarPtr &s) {
  MS_EXCEPTION_IF_NULL(s);
  if (s->isa<Int64Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<int64_t>(s)));
  } else if (s->isa<FP32Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<float>(s)));
  } else if (s->isa<BF16Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<bfloat16>(s)));
  } else if (s->isa<FP64Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<double>(s)));
  } else if (s->isa<Int32Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<int32_t>(s)));
  } else if (s->isa<Int16Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<int16_t>(s)));
  } else if (s->isa<Int8Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<int8_t>(s)));
  } else if (s->isa<UInt8Imm>()) {
    return std::make_pair(true, static_cast<T>(GetValue<uint8_t>(s)));
  }
  return std::make_pair(false, T(0));
}

ShapeVector GetReduceDim(const std::optional<ValueTuplePtr> &dim, size_t rank) {
  ShapeVector dim_value;
  dim_value.reserve(rank);
  if (dim.has_value()) {
    auto dim_data = dim.value()->value();
    for (const auto &dim_item : dim_data) {
      dim_value.push_back(dim_item->cast<Int64ImmPtr>()->value());
    }
  } else {
    for (int64_t i = 0; i < static_cast<int64_t>(rank); ++i) {
      dim_value.push_back(i);
    }
  }
  return dim_value;
}

template <typename F, typename... Args>
void DvmCall(OpRunner *op, const F &func, const Args &... inputs) {
  size_t stream = op->stream_id();
  const DeviceContext *context = op->device_context();
  op->ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(context, stream, inputs...);
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(context, stream));
  MS_LOG(DEBUG) << "kernel id is " << k->id();
  auto tensor = func(k);
  tensor->set_need_pipeline_sync(true);
  auto &outputs = const_cast<std::vector<tensor::BaseTensorPtr> &>(op->outputs());
  outputs.emplace_back(std::move(tensor));
  op->CreateOutputSimpleInfoForView();
}

void UnaryCall(const OpRunnerPtr &op, const BaseTensorPtr &input, std::vector<tensor::BaseTensorPtr> *outputs,
               dvm::UnaryOpType op_type) {
  op->ProfileMemoryInfo();
  auto device_context = op->device_context();
  auto stream_id = op->stream_id();
  // invoke this function before calling DvmKernelAscend::Input which needs DeviceAddress
  PyBoostUtils::PrepareOpInputs(device_context, stream_id, input);
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context, stream_id));
  MS_LOG(DEBUG) << "kernel id is " << k->id();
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
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context, stream_id));
  MS_LOG(DEBUG) << "kernel id is " << k->id();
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
  DvmCall(
    this,
    [&input_tensor, dst_type](DvmKernelAscend *k) -> BaseTensorPtr {
      auto src_obj = k->Input(input_tensor);
      auto dst_dtype = k->TransType(dst_type);
      if (dst_dtype == dvm::DType::kBFloat16) {
        dst_dtype = dvm::DType::kFloat32;
      }
      auto obj = k->kernel_.Cast(src_obj, dst_dtype);
      return k->Output(obj, dst_type, input_tensor->shape());
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Cast);

tensor::BaseTensorPtr AbsAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return AbsAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), input_tensor, &outputs_, dvm::UnaryOpType::kAbs);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Abs);

tensor::BaseTensorPtr NegAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return NegAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), -1.0f);
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Neg);

tensor::BaseTensorPtr ExpAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return ExpAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), input_tensor, &outputs_, dvm::UnaryOpType::kExp);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Exp);

tensor::BaseTensorPtr SqrtAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return SqrtAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kSqrt);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sqrt);

tensor::BaseTensorPtr ReciprocalAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return ReciprocalAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kReciprocal);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Reciprocal);

tensor::BaseTensorPtr LogicalNotAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return LogicalNotAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kLogicalNot);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, LogicalNot);

tensor::BaseTensorPtr IsFiniteAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return IsFiniteAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kIsFinite);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, IsFinite);

tensor::BaseTensorPtr RoundAscendDvm::Call(const BaseTensorPtr &x_tensor, const Int64ImmPtr &decimals) {
  if (!InputCheck(x_tensor) || decimals->value() != 0) {
    return RoundAscend::Call(x_tensor, decimals);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kRound);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Round);

tensor::BaseTensorPtr CeilAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return CeilAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kCeil);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Ceil);

tensor::BaseTensorPtr FloorAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return FloorAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kFloor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Floor);

tensor::BaseTensorPtr TruncAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return TruncAscend::Call(x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  UnaryCall(get_op(), x_tensor, &outputs_, dvm::UnaryOpType::kTrunc);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Trunc);

tensor::BaseTensorPtr EqualAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return EqualAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kEqual);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Equal);

tensor::BaseTensorPtr NotEqualAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return NotEqualAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kNotEqual);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, NotEqual);

tensor::BaseTensorPtr GreaterAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return GreaterAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kGreater);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Greater);

tensor::BaseTensorPtr GreaterEqualAscendDvm::Call(const BaseTensorPtr &input_tensor,
                                                  const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return GreaterEqualAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kGreaterEqual);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, GreaterEqual);

tensor::BaseTensorPtr LessAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LessAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kLess);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Less);

tensor::BaseTensorPtr LessEqualAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LessEqualAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kLessEqual);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, LessEqual);

tensor::BaseTensorPtr AddAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return AddAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kAdd);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Add);

tensor::BaseTensorPtr MulAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MulAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kMul);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Mul);

tensor::BaseTensorPtr SubAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return SubAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kSub);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sub);

tensor::BaseTensorPtr DivAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return DivAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kDiv);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Div);

tensor::BaseTensorPtr PowAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return PowAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kPow);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Pow);

tensor::BaseTensorPtr MaximumAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MaximumAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kMaximum);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Maximum);

tensor::BaseTensorPtr MinimumAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MinimumAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kMinimum);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Minimum);

tensor::BaseTensorPtr LogicalAndAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LogicalAndAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kLogicalAnd);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, LogicalAnd);

tensor::BaseTensorPtr LogicalOrAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LogicalOrAscend::Call(input_tensor, other_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  BinaryCall(get_op(), input_tensor, other_tensor, &outputs_, dvm::BinaryOpType::kLogicalOr);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, LogicalOr);

tensor::BaseTensorPtr SigmoidAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return SigmoidAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), -1.0f);
      auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
      auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kReciprocal, add_exp);
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Sigmoid);

tensor::BaseTensorPtr SigmoidGradAscendDvm::Call(const BaseTensorPtr &y_tensor, const BaseTensorPtr &dy_tensor) {
  if (!InputCheck(y_tensor) || !InputCheck(dy_tensor)) {
    return SigmoidGradAscend::Call(y_tensor, dy_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&y_tensor, &dy_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto y_obj = k->Input(y_tensor);
      auto one_sub_y = k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f, y_obj);
      auto y_mul_dy = k->kernel_.Binary(dvm::BinaryOpType::kMul, y_obj, k->Input(dy_tensor));
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, one_sub_y, y_mul_dy);
      return k->Output(obj, y_tensor->data_type(), y_tensor->shape());
    },
    y_tensor, dy_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, SigmoidGrad);

tensor::BaseTensorPtr SiLUAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return SiLUAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto input_obj = k->Input(input_tensor);
      auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, input_obj, -1.0f);
      auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
      auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kDiv, input_obj, add_exp);
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, SiLU);

tensor::BaseTensorPtr SiLUGradAscendDvm::Call(const BaseTensorPtr &dout_tensor, const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor) || !InputCheck(dout_tensor)) {
    return SiLUGradAscend::Call(dout_tensor, x_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&dout_tensor, &x_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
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
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    dout_tensor, x_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, SiLUGrad);

tensor::BaseTensorPtr GeLUAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return GeLUAscend::Call(input_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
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
      return k->Output(result, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, GeLU);

tensor::BaseTensorPtr GeLUGradAscendDvm::Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor,
                                              const BaseTensorPtr &y_tensor) {
  if (!InputCheck(dy_tensor) || !InputCheck(x_tensor)) {
    return GeLUGradAscend::Call(dy_tensor, x_tensor, y_tensor);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&dy_tensor, &x_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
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
      return k->Output(result, x_tensor->data_type(), x_tensor->shape());
    },
    dy_tensor, x_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, GeLUGrad);

tensor::BaseTensorPtr SumExtAscendDvm::Call(const BaseTensorPtr &input_tensor, const std::optional<ValueTuplePtr> &dim,
                                            const BoolImmPtr &keepdim, const std::optional<Int64ImmPtr> &dtype) {
  auto dst_type = dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : kMetaTypeNone;
  if (!InputCheck(input_tensor) || (dst_type != kMetaTypeNone && !IsSupportType(dst_type))) {
    return SumExtAscend::Call(input_tensor, dim, keepdim, dtype);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto input_obj = k->kernel_.Cast(k->Input(input_tensor), dvm::DType::kFloat32);
      auto dim_value = GetReduceDim(dim, input_tensor->shape().size());
      auto reduce_obj =
        k->kernel_.Reduce(dvm::ReduceOpType::kSum, input_obj, k->GetShapeRef(dim_value), keepdim->value());
      auto output_type = input_tensor->data_type();
      auto dst_dtype = k->TransType(output_type);
      if (dst_type != kMetaTypeNone) {
        dst_dtype = k->TransType(dst_type);
        output_type = dst_type;
      }
      if (dst_dtype == dvm::DType::kBFloat16) {
        dst_dtype = dvm::DType::kFloat32;
      }
      reduce_obj = k->kernel_.Cast(reduce_obj, dst_dtype);
      return k->Output(reduce_obj, output_type, k->GetShape(reduce_obj));
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, SumExt);

tensor::BaseTensorPtr AddExtAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor,
                                            const ScalarPtr &alpha) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return AddExtAscend::Call(input_tensor, other_tensor, alpha);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto [succ, scalar] = GetScalarValue<float>(alpha);
      if (!succ) {
        return AddExtAscend::Call(input_tensor, other_tensor, alpha);
      }
      auto input_obj = k->Input(input_tensor);
      auto other_obj = k->Input(other_tensor);
      if (scalar != 1.0) {
        other_obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, other_obj, scalar);
      }
      auto out_obj = k->kernel_.Binary(dvm::BinaryOpType::kAdd, input_obj, other_obj);
      return k->Output(out_obj, input_tensor->data_type(), k->GetShape(out_obj));
    },
    input_tensor, other_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, AddExt);

tensor::BaseTensorPtr TileAscendDvm::Call(const BaseTensorPtr &input_tensor, const ValueTuplePtr &dims) {
  if (!InputCheck(input_tensor)) {
    return TileAscend::Call(input_tensor, dims);
  }
  auto input_shape = input_tensor->shape();
  ShapeVector output_shape = ConvertValueTupleToVector<int64_t>(dims);
  ops::AdaptShapeAndMultipies(&input_shape, &output_shape);
  for (size_t i = 0; i < output_shape.size(); ++i) {
    if (output_shape[i] != 1 && input_shape[i] != 1) {
      return TileAscend::Call(input_tensor, dims);
    }
    output_shape[i] *= input_shape[i];
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  DvmCall(
    this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto out_obj = k->kernel_.Broadcast(k->Input(input_tensor), k->GetShapeRef(output_shape));
      return k->Output(out_obj, input_tensor->data_type(), output_shape);
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Tile);

tensor::BaseTensorPtr NormAscendDvm::Call(const BaseTensorPtr &input_tensor, const FP32ImmPtr &p,
                                          const std::optional<ValueTuplePtr> &dim, const BoolImmPtr &keepdim,
                                          const std::optional<Int64ImmPtr> &dtype) {
  auto input_type = input_tensor->data_type();
  auto output_type =
    dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : input_tensor->data_type();
  if (!IsSupportType(input_type) || !IsSupportType(output_type)) {
    return NormAscend::Call(input_tensor, p, dim, keepdim, dtype);
  }
  MS_LOG(DEBUG) << op_name() << " call start";
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context_, stream_id_));
  if (!k->HasTensor(input_tensor)) {
    // current reduce op can not fuse with its input, flush here to avoid generating a huge dvm kernel(e.g. global norm)
    DvmKernelFlush();
  }
  DvmCall(
    this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto dim_value = GetReduceDim(dim, input_tensor->shape().size());
      auto input_obj = k->kernel_.Cast(k->Input(input_tensor), dvm::DType::kFloat32);
      dvm::NDObject *out_obj = nullptr;
      auto p_value = p->value();
      if (p_value == 2.0f) {
        auto x_square = k->kernel_.Binary(dvm::BinaryOpType::kMul, input_obj, input_obj);
        auto x_sum = k->kernel_.Reduce(dvm::ReduceOpType::kSum, x_square, k->GetShapeRef(dim_value), keepdim->value());
        out_obj = k->kernel_.Unary(dvm::UnaryOpType::kSqrt, x_sum);
      } else {
        auto x_abs = k->kernel_.Unary(dvm::UnaryOpType::kAbs, input_obj);
        auto x_pow = k->kernel_.Binary(dvm::BinaryOpType::kPow, x_abs, p_value);
        auto x_sum = k->kernel_.Reduce(dvm::ReduceOpType::kSum, x_pow, k->GetShapeRef(dim_value), keepdim->value());
        out_obj = k->kernel_.Binary(dvm::BinaryOpType::kPow, x_sum, 1.0f / p_value);
      }
      if (input_type != kNumberTypeBFloat16) {
        out_obj = k->kernel_.Cast(out_obj, k->TransType(input_type));
      }
      return k->Output(out_obj, output_type, k->GetShape(out_obj));
    },
    input_tensor);
  MS_LOG(DEBUG) << op_name() << " call end";
  return outputs_.front();
}
MS_REG_PYBOOST_DVM_OP(Ascend, Norm);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
