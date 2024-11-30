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
#include <string>
#include <tuple>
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
void DvmCall(const std::string &op_name, OpRunner *op, const F &func, const Args &... inputs) {
  size_t stream = op->stream_id();
  const DeviceContext *context = op->device_context();
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(context, stream));
  MS_LOG(DEBUG) << op_name << " call start, kernel id is " << k->id();
  op->ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(context, stream, inputs...);
  auto tensor = func(k);
  tensor->set_need_pipeline_sync(true);
  auto &outputs = const_cast<std::vector<tensor::BaseTensorPtr> &>(op->outputs());
  outputs.emplace_back(std::move(tensor));
  op->CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name << " call end, kernel id is " << k->id();
}

tensor::BaseTensorPtr NormCompute(DvmKernelAscend *k, const BaseTensorPtr &x_tensor, const FP32ImmPtr &ord,
                                  const std::optional<ValueTuplePtr> &dim, const BoolImmPtr &keepdim,
                                  TypeId output_type) {
  auto dim_value = GetReduceDim(dim, x_tensor->shape().size());
  auto input_obj = k->kernel_.Cast(k->Input(x_tensor), dvm::DType::kFloat32);
  dvm::NDObject *out_obj = nullptr;
  auto ord_value = ord->value();
  if (ord_value == 2.0f) {
    auto x_square = k->kernel_.Binary(dvm::BinaryOpType::kMul, input_obj, input_obj);
    auto x_sum = k->kernel_.Reduce(dvm::ReduceOpType::kSum, x_square, k->GetShapeRef(dim_value), keepdim->value());
    out_obj = k->kernel_.Unary(dvm::UnaryOpType::kSqrt, x_sum);
  } else {
    auto x_abs = k->kernel_.Unary(dvm::UnaryOpType::kAbs, input_obj);
    auto x_pow = k->kernel_.Binary(dvm::BinaryOpType::kPow, x_abs, ord_value);
    auto x_sum = k->kernel_.Reduce(dvm::ReduceOpType::kSum, x_pow, k->GetShapeRef(dim_value), keepdim->value());
    out_obj = k->kernel_.Binary(dvm::BinaryOpType::kPow, x_sum, 1.0f / ord_value);
  }
  auto input_type = x_tensor->data_type();
  if (input_type != kNumberTypeBFloat16) {
    out_obj = k->kernel_.Cast(out_obj, k->TransType(input_type));
  }
  return k->Output(out_obj, output_type, k->GetShape(out_obj));
}
}  // namespace

tensor::BaseTensorPtr CastAscendDvm::Call(const BaseTensorPtr &input_tensor, const Int64ImmPtr &dtype) {
  auto dst_type = static_cast<TypeId>(GetValue<int64_t>(dtype));
  if (!InputCheck(input_tensor) || !IsSupportType(dst_type)) {
    return CastAscend::Call(input_tensor, dtype);
  }
  DvmCall(
    op_name_, this,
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
  return outputs_.front();
}

tensor::BaseTensorPtr AbsAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return AbsAscend::Call(input_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kAbs, k->Input(input_tensor));
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr NegAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return NegAscend::Call(input_tensor);
  }
  DvmCall(
    op_name_, this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), -1.0f);
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr ExpAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return ExpAscend::Call(input_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kExp, k->Input(input_tensor));
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr SqrtAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return SqrtAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kSqrt, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr ReciprocalAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return ReciprocalAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kReciprocal, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr LogicalNotAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return LogicalNotAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kLogicalNot, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr IsFiniteAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return IsFiniteAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kIsFinite, k->Input(x_tensor));
      return k->Output(obj, kNumberTypeBool, x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr RoundAscendDvm::Call(const BaseTensorPtr &x_tensor, const Int64ImmPtr &decimals) {
  if (!InputCheck(x_tensor) || decimals->value() != 0) {
    return RoundAscend::Call(x_tensor, decimals);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kRound, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr CeilAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return CeilAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kCeil, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr FloorAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return FloorAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kFloor, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr TruncAscendDvm::Call(const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor)) {
    return TruncAscend::Call(x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kTrunc, k->Input(x_tensor));
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr EqualAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return EqualAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kEqual, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, kNumberTypeBool, k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr NotEqualAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return NotEqualAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kNotEqual, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, kNumberTypeBool, k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr GreaterAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return GreaterAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kGreater, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, kNumberTypeBool, k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr GreaterEqualAscendDvm::Call(const BaseTensorPtr &input_tensor,
                                                  const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return GreaterEqualAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kGreaterEqual, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, kNumberTypeBool, k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr LessAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LessAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kLess, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, kNumberTypeBool, k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr LessEqualAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LessEqualAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kLessEqual, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, kNumberTypeBool, k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr AddAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return AddAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kAdd, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr MulAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MulAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr SubAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return SubAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kSub, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr DivAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return DivAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kDiv, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr PowAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return PowAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kPow, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr MaximumAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MaximumAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMaximum, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr MinimumAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return MinimumAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMinimum, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr LogicalAndAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LogicalAndAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kLogicalAnd, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr LogicalOrAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return LogicalOrAscend::Call(input_tensor, other_tensor);
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kLogicalOr, k->Input(input_tensor), k->Input(other_tensor));
      return k->Output(obj, input_tensor->data_type(), k->GetShape(obj));
    },
    input_tensor, other_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr SigmoidAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return SigmoidAscend::Call(input_tensor);
  }
  DvmCall(
    op_name_, this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, k->Input(input_tensor), -1.0f);
      auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
      auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
      auto obj = k->kernel_.Unary(dvm::UnaryOpType::kReciprocal, add_exp);
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr SigmoidGradAscendDvm::Call(const BaseTensorPtr &y_tensor, const BaseTensorPtr &dy_tensor) {
  if (!InputCheck(y_tensor) || !InputCheck(dy_tensor)) {
    return SigmoidGradAscend::Call(y_tensor, dy_tensor);
  }
  DvmCall(
    op_name_, this,
    [&y_tensor, &dy_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto y_obj = k->Input(y_tensor);
      auto one_sub_y = k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f, y_obj);
      auto y_mul_dy = k->kernel_.Binary(dvm::BinaryOpType::kMul, y_obj, k->Input(dy_tensor));
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, one_sub_y, y_mul_dy);
      return k->Output(obj, y_tensor->data_type(), y_tensor->shape());
    },
    y_tensor, dy_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr SiLUAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return SiLUAscend::Call(input_tensor);
  }
  DvmCall(
    op_name_, this,
    [&input_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto input_obj = k->Input(input_tensor);
      auto input_type = k->kernel_.GetDType(input_obj);
      auto need_cast = input_tensor->data_type() == kNumberTypeFloat16;
      if (need_cast) {
        input_obj = k->kernel_.Cast(input_obj, dvm::DType::kFloat32);
      }
      auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, input_obj, -1.0f);
      auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
      auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kDiv, input_obj, add_exp);
      if (need_cast) {
        obj = k->kernel_.Cast(obj, input_type);
      }
      return k->Output(obj, input_tensor->data_type(), input_tensor->shape());
    },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr SiLUGradAscendDvm::Call(const BaseTensorPtr &dout_tensor, const BaseTensorPtr &x_tensor) {
  if (!InputCheck(x_tensor) || !InputCheck(dout_tensor)) {
    return SiLUGradAscend::Call(dout_tensor, x_tensor);
  }
  DvmCall(
    op_name_, this,
    [&dout_tensor, &x_tensor](DvmKernelAscend *k) -> BaseTensorPtr {
      auto dout_obj = k->Input(dout_tensor);
      auto x_obj = k->Input(x_tensor);
      auto x_type = k->kernel_.GetDType(x_obj);
      auto need_cast = x_tensor->data_type() == kNumberTypeFloat16;
      if (need_cast) {
        x_obj = k->kernel_.Cast(x_obj, dvm::DType::kFloat32);
        dout_obj = k->kernel_.Cast(dout_obj, dvm::DType::kFloat32);
      }
      auto neg_x = k->kernel_.Binary(dvm::BinaryOpType::kMul, x_obj, -1.0f);
      auto exp_neg_x = k->kernel_.Unary(dvm::UnaryOpType::kExp, neg_x);
      auto add_exp = k->kernel_.Binary(dvm::BinaryOpType::kAdd, exp_neg_x, 1.0f);
      auto sigmod = k->kernel_.Unary(dvm::UnaryOpType::kReciprocal, add_exp);
      auto out = k->kernel_.Binary(dvm::BinaryOpType::kDiv, x_obj, add_exp);
      auto sigmod_out0 = k->kernel_.Binary(dvm::BinaryOpType::kAdd, sigmod, out);
      auto sigmod_out1 = k->kernel_.Binary(dvm::BinaryOpType::kMul, sigmod, out);
      auto sub_res = k->kernel_.Binary(dvm::BinaryOpType::kSub, sigmod_out0, sigmod_out1);
      auto obj = k->kernel_.Binary(dvm::BinaryOpType::kMul, sub_res, dout_obj);
      if (need_cast) {
        obj = k->kernel_.Cast(obj, x_type);
      }
      return k->Output(obj, x_tensor->data_type(), x_tensor->shape());
    },
    dout_tensor, x_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr GeLUAscendDvm::Call(const BaseTensorPtr &input_tensor) {
  if (!InputCheck(input_tensor)) {
    return GeLUAscend::Call(input_tensor);
  }
  DvmCall(
    op_name_, this,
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
  return outputs_.front();
}

tensor::BaseTensorPtr GeLUGradAscendDvm::Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor,
                                              const BaseTensorPtr &y_tensor) {
  if (!InputCheck(dy_tensor) || !InputCheck(x_tensor)) {
    return GeLUGradAscend::Call(dy_tensor, x_tensor, y_tensor);
  }
  DvmCall(
    op_name_, this,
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
  return outputs_.front();
}

tensor::BaseTensorPtr SumExtAscendDvm::Call(const BaseTensorPtr &input_tensor, const std::optional<ValueTuplePtr> &dim,
                                            const BoolImmPtr &keepdim, const std::optional<Int64ImmPtr> &dtype) {
  auto dst_type = dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : kMetaTypeNone;
  if (!InputCheck(input_tensor) || (dst_type != kMetaTypeNone && !IsSupportType(dst_type))) {
    return SumExtAscend::Call(input_tensor, dim, keepdim, dtype);
  }
  DvmCall(
    op_name_, this,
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
  return outputs_.front();
}

tensor::BaseTensorPtr AddExtAscendDvm::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor,
                                            const ScalarPtr &alpha) {
  if (!InputCheck(input_tensor) || !InputCheck(other_tensor)) {
    return AddExtAscend::Call(input_tensor, other_tensor, alpha);
  }
  DvmCall(
    op_name_, this,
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
  return outputs_.front();
}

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
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr {
      auto out_obj = k->kernel_.Broadcast(k->Input(input_tensor), k->GetShapeRef(output_shape));
      return k->Output(out_obj, input_tensor->data_type(), output_shape);
    },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr NormAscendDvm::Call(const BaseTensorPtr &input_tensor, const FP32ImmPtr &p,
                                          const std::optional<ValueTuplePtr> &dim, const BoolImmPtr &keepdim,
                                          const std::optional<Int64ImmPtr> &dtype) {
  auto input_type = input_tensor->data_type();
  auto output_type =
    dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : input_tensor->data_type();
  if (!IsSupportType(input_type) || !IsSupportType(output_type)) {
    return NormAscend::Call(input_tensor, p, dim, keepdim, dtype);
  }
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context_, stream_id_));
  if (!k->HasTensor(input_tensor)) {
    // current reduce op can not fuse with its input, flush here to avoid generating a huge dvm kernel(e.g. global norm)
    DvmKernelFlush();
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr { return NormCompute(k, input_tensor, p, dim, keepdim, output_type); },
    input_tensor);
  return outputs_.front();
}

tensor::BaseTensorPtr LinalgVectorNormAscendDvm::Call(const BaseTensorPtr &x_tensor, const FP32ImmPtr &ord,
                                                      const std::optional<ValueTuplePtr> &dim,
                                                      const BoolImmPtr &keepdim,
                                                      const std::optional<Int64ImmPtr> &dtype) {
  auto input_type = x_tensor->data_type();
  auto output_type = dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : x_tensor->data_type();
  if (!IsSupportType(input_type) || !IsSupportType(output_type)) {
    return LinalgVectorNormAscend::Call(x_tensor, ord, dim, keepdim, dtype);
  }
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context_, stream_id_));
  if (!k->HasTensor(x_tensor)) {
    // current reduce op can not fuse with its input, flush here to avoid generating a huge dvm kernel(e.g. global norm)
    DvmKernelFlush();
  }
  DvmCall(
    op_name_, this,
    [&](DvmKernelAscend *k) -> BaseTensorPtr { return NormCompute(k, x_tensor, ord, dim, keepdim, output_type); },
    x_tensor);
  return outputs_.front();
}

std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr, tensor::BaseTensorPtr> AdamWAscendDvm::Call(
  const BaseTensorPtr &var_tensor, const BaseTensorPtr &m_tensor, const BaseTensorPtr &v_tensor,
  const BaseTensorPtr &max_v_tensor, const BaseTensorPtr &gradient_tensor, const BaseTensorPtr &step_tensor,
  const FP32ImmPtr &lr, const FP32ImmPtr &beta1, const FP32ImmPtr &beta2, const FP32ImmPtr &decay,
  const FP32ImmPtr &eps, const BoolImmPtr &amsgrad, const BoolImmPtr &maximize) {
  auto var_type = var_tensor->data_type();
  bool all_contiguous = var_tensor->is_contiguous() && m_tensor->is_contiguous() && v_tensor->is_contiguous() &&
                        max_v_tensor->is_contiguous() && gradient_tensor->is_contiguous() &&
                        step_tensor->is_contiguous();
  const auto lr_imm = GetValue<float>(lr);
  const auto beta1_imm = GetValue<float>(beta1);
  const auto beta2_imm = GetValue<float>(beta2);
  const auto decay_imm = GetValue<float>(decay);
  const auto epsilon_imm = GetValue<float>(eps);
  const auto amsgrad_imm = GetValue<bool>(amsgrad);
  const auto maximize_imm = GetValue<bool>(maximize);
  // input check
  if (!all_contiguous || var_type != kNumberTypeFloat32 || m_tensor->data_type() != var_type ||
      v_tensor->data_type() != var_type || (maximize_imm && max_v_tensor->data_type() != var_type) ||
      gradient_tensor->data_type() != var_type) {
    return AdamWAscend::Call(var_tensor, m_tensor, v_tensor, max_v_tensor, gradient_tensor, step_tensor, lr, beta1,
                             beta2, decay, eps, amsgrad, maximize);
  }
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context_, stream_id_));
  MS_LOG(DEBUG) << op_name() << " call start, kernel id is " << k->id();
  ProfileMemoryInfo();
  if (amsgrad_imm) {
    PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, var_tensor, m_tensor, v_tensor, max_v_tensor,
                                  gradient_tensor, step_tensor);
  } else {
    PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, var_tensor, m_tensor, v_tensor, gradient_tensor,
                                  step_tensor);
  }
  auto var_obj = k->Input(var_tensor);
  auto m_obj = k->Input(m_tensor);
  auto v_obj = k->Input(v_tensor);
  auto gradient_obj = k->Input(gradient_tensor);
  auto step_obj = k->Input(step_tensor);
  auto grad = maximize_imm ? k->kernel_.Binary(dvm::BinaryOpType::kMul, gradient_obj, -1.0f) : gradient_obj;
  // m_t <-- beta1 * m + (1 - beta1) * grad
  auto m_t = k->kernel_.Binary(dvm::BinaryOpType::kAdd, k->kernel_.Binary(dvm::BinaryOpType::kMul, m_obj, beta1_imm),
                               k->kernel_.Binary(dvm::BinaryOpType::kMul, grad, 1.0f - beta1_imm));
  // v_t <-- beta2 * v + (1 - beta2) * grad^2
  auto v_t =
    k->kernel_.Binary(dvm::BinaryOpType::kAdd, k->kernel_.Binary(dvm::BinaryOpType::kMul, v_obj, beta2_imm),
                      k->kernel_.Binary(dvm::BinaryOpType::kMul, k->kernel_.Binary(dvm::BinaryOpType::kMul, grad, grad),
                                        1.0f - beta2_imm));
  // var_t <-- var - lr * deday * var
  auto var_t =
    decay_imm == 0.0f ? var_obj : k->kernel_.Binary(dvm::BinaryOpType::kMul, var_obj, 1.0f - lr_imm * decay_imm);
  // real step is step + 1
  auto step_value = step_tensor->data_type() == var_type ? step_obj : k->kernel_.Cast(step_obj, k->TransType(var_type));
  step_value = k->kernel_.Binary(dvm::BinaryOpType::kAdd, step_value, 1.0f);
  // var_t <-- var_t - (m_t * lr / (1 - beta1^t)) / (sqrt(max(max_v, v_t) / (1 - beta2^t)) + eps)
  auto scale1 = k->kernel_.Binary(dvm::BinaryOpType::kDiv, lr_imm,
                                  k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f,
                                                    k->kernel_.Binary(dvm::BinaryOpType::kPow, beta1_imm, step_value)));
  auto m_t_scale = k->kernel_.Binary(dvm::BinaryOpType::kMul, m_t, scale1);
  auto v_t_used = amsgrad_imm ? k->kernel_.Binary(dvm::BinaryOpType::kMaximum, k->Input(max_v_tensor), v_t) : v_t;
  auto scale2 = k->kernel_.Binary(dvm::BinaryOpType::kDiv, 1.0f,
                                  k->kernel_.Binary(dvm::BinaryOpType::kSub, 1.0f,
                                                    k->kernel_.Binary(dvm::BinaryOpType::kPow, beta2_imm, step_value)));
  auto v_t_sqrt =
    k->kernel_.Unary(dvm::UnaryOpType::kSqrt, k->kernel_.Binary(dvm::BinaryOpType::kMul, v_t_used, scale2));
  var_t = k->kernel_.Binary(dvm::BinaryOpType::kSub, var_t,
                            k->kernel_.Binary(dvm::BinaryOpType::kDiv, m_t_scale,
                                              k->kernel_.Binary(dvm::BinaryOpType::kAdd, v_t_sqrt, epsilon_imm)));
  // update
  outputs_.push_back(var_tensor);
  k->Output(outputs_[kIndex0], var_t);
  outputs_.push_back(m_tensor);
  k->Output(outputs_[kIndex1], m_t);
  outputs_.push_back(v_tensor);
  k->Output(outputs_[kIndex2], v_t);
  for (const auto &output : outputs_) {
    output->set_need_pipeline_sync(true);
  }
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end, kernel id is " << k->id();
  DvmKernelFlush();
  return std::make_tuple(outputs_[kIndex0], outputs_[kIndex1], outputs_[kIndex2]);
}

tensor::BaseTensorPtr InplaceCopyAscendDvm::Call(const BaseTensorPtr &variable_tensor,
                                                 const BaseTensorPtr &value_tensor) {
  if (!InputCheck(variable_tensor) || !InputCheck(value_tensor)) {
    return InplaceCopyAscend::Call(variable_tensor, value_tensor);
  }
  auto k = static_cast<DvmKernelAscend *>(DvmKernelManager::Instance().Get(device_context_, stream_id_));
  MS_LOG(DEBUG) << op_name() << " call start, kernel id is " << k->id();
  ProfileMemoryInfo();
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, variable_tensor, value_tensor);
  // copy value_tensor to variable_tensor
  auto value_obj = k->Input(value_tensor);
  if (value_tensor->shape() != variable_tensor->shape()) {
    value_obj = k->kernel_.Broadcast(value_obj, k->GetShapeRef(variable_tensor->shape()));
  }
  outputs_.push_back(variable_tensor);
  k->Output(outputs_[0], value_obj);
  outputs_[0]->set_need_pipeline_sync(true);
  CreateOutputSimpleInfoForView();
  MS_LOG(DEBUG) << op_name() << " call end, kernel id is " << k->id();
  DvmKernelFlush();
  return outputs_[0];
}

MS_REG_PYBOOST_DVM_OP(Ascend, Cast);
MS_REG_PYBOOST_DVM_OP(Ascend, Abs);
MS_REG_PYBOOST_DVM_OP(Ascend, Neg);
MS_REG_PYBOOST_DVM_OP(Ascend, Exp);
MS_REG_PYBOOST_DVM_OP(Ascend, Sqrt);
MS_REG_PYBOOST_DVM_OP(Ascend, Reciprocal);
MS_REG_PYBOOST_DVM_OP(Ascend, LogicalNot);
MS_REG_PYBOOST_DVM_OP(Ascend, IsFinite);
MS_REG_PYBOOST_DVM_OP(Ascend, Round);
MS_REG_PYBOOST_DVM_OP(Ascend, Ceil);
MS_REG_PYBOOST_DVM_OP(Ascend, Floor);
MS_REG_PYBOOST_DVM_OP(Ascend, Trunc);
MS_REG_PYBOOST_DVM_OP(Ascend, Equal);
MS_REG_PYBOOST_DVM_OP(Ascend, NotEqual);
MS_REG_PYBOOST_DVM_OP(Ascend, Greater);
MS_REG_PYBOOST_DVM_OP(Ascend, GreaterEqual);
MS_REG_PYBOOST_DVM_OP(Ascend, Less);
MS_REG_PYBOOST_DVM_OP(Ascend, LessEqual);
MS_REG_PYBOOST_DVM_OP(Ascend, Add);
MS_REG_PYBOOST_DVM_OP(Ascend, Mul);
MS_REG_PYBOOST_DVM_OP(Ascend, Sub);
MS_REG_PYBOOST_DVM_OP(Ascend, Div);
MS_REG_PYBOOST_DVM_OP(Ascend, Pow);
MS_REG_PYBOOST_DVM_OP(Ascend, Maximum);
MS_REG_PYBOOST_DVM_OP(Ascend, Minimum);
MS_REG_PYBOOST_DVM_OP(Ascend, LogicalAnd);
MS_REG_PYBOOST_DVM_OP(Ascend, LogicalOr);
MS_REG_PYBOOST_DVM_OP(Ascend, Sigmoid);
MS_REG_PYBOOST_DVM_OP(Ascend, SigmoidGrad);
MS_REG_PYBOOST_DVM_OP(Ascend, SiLU);
MS_REG_PYBOOST_DVM_OP(Ascend, SiLUGrad);
MS_REG_PYBOOST_DVM_OP(Ascend, GeLU);
MS_REG_PYBOOST_DVM_OP(Ascend, GeLUGrad);
MS_REG_PYBOOST_DVM_OP(Ascend, SumExt);
MS_REG_PYBOOST_DVM_OP(Ascend, AddExt);
MS_REG_PYBOOST_DVM_OP(Ascend, Tile);
MS_REG_PYBOOST_DVM_OP(Ascend, Norm);
MS_REG_PYBOOST_DVM_OP(Ascend, LinalgVectorNorm);
MS_REG_PYBOOST_DVM_OP(Ascend, AdamW);
MS_REG_PYBOOST_DVM_OP(Ascend, InplaceCopy);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
