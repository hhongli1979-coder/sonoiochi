/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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

#include "src/litert/delegate/npu/op/matmul_npu.h"
#include "src/litert/delegate/npu/npu_converter_utils.h"
#include "nnacl/base/broadcast_to.h"
#include "nnacl/errorcode.h"
namespace mindspore::lite {
constexpr int X1_INDEX = 0;
constexpr int X2_INDEX = 1;
constexpr int BIAS_INDEX = 2;
constexpr int MATMUL_INPUT_SIZE = 3;
constexpr int MIN_MATMUL_INPUTS_NUMBER = 2;
constexpr int BATCH_MATMUL_MAX_SHAPE = 1024;
constexpr int HW_H = 0;
constexpr int HW_W = 1;

bool MatMulNPUOp::IsMatMulSupport(const schema::Primitive *primitive) {
  /* The limitations on 'hiai::op::MatMul':
   *  1. only supports two-dimension inputs
   *  2. x1_shape[-1](after being transposed if 'transpose_x1' is true) must match x2_shape[-2](after being transposed
   * if 'transpose_x2' is true).
   * */
  if (x1_shape_.size() != DIMENSION_2D || x2_shape_.size() != DIMENSION_2D) {
    MS_LOG(WARNING) << "NPU op MatMul only supports inputs with two-dimension.";
    return false;
  }
  auto matmul_prim = primitive->value_as_MatMulFusion();
  if (matmul_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for node:" << name_;
    return false;
  }
  auto transpose_a = matmul_prim->transpose_a();
  auto transpose_b = matmul_prim->transpose_b();
  if ((!transpose_a && !transpose_b) && (x1_shape_[HW_W] != x2_shape_[HW_H])) {
    MS_LOG(WARNING) << "When both 'transpose_a' and 'transpose_b' are false, x1_shape[" << HW_W
                    << "] must match x2_shape[" << HW_H << "], but gets " << x1_shape_[HW_W] << " and "
                    << x2_shape_[HW_H] << " separately.";
    return false;
  } else if ((transpose_a && !transpose_b) && (x1_shape_[HW_H] != x2_shape_[HW_H])) {
    MS_LOG(WARNING) << "When 'transpose_a' is true and 'transpose_b' is false, x1_shape[" << HW_H
                    << "] must match x2_shape[" << HW_H << "], but gets " << x1_shape_[HW_H] << " and "
                    << x2_shape_[HW_H] << " separately.";
    return false;
  } else if ((!transpose_a && transpose_b) && (x1_shape_[HW_W] != x2_shape_[HW_W])) {
    MS_LOG(WARNING) << "When 'transpose_a' is false and 'transpose_b' is true, x1_shape[" << HW_W
                    << "] must match x2_shape[" << HW_W << "], but gets " << x1_shape_[HW_W] << " and "
                    << x2_shape_[HW_W] << " separately.";
    return false;
  } else if ((transpose_a && transpose_b) && (x1_shape_[HW_H] != x2_shape_[HW_W])) {
    MS_LOG(WARNING) << "When both 'transpose_a' and 'transpose_b' are true, x1_shape[" << HW_H
                    << "] must match x2_shape[" << HW_W << "], but gets " << x1_shape_[HW_H] << " and "
                    << x2_shape_[HW_W] << " separately.";
    return false;
  } else {
    return true;
  }
}

void MatMulNPUOp::BroadCastInputsToSameDimension() {
  std::vector<int64_t> x1_shape_reverse;
  std::vector<int64_t> x2_shape_reverse;
  std::reverse_copy(x1_shape_.begin(), x1_shape_.end(), std::back_inserter(x1_shape_reverse));
  std::reverse_copy(x2_shape_.begin(), x2_shape_.end(), std::back_inserter(x2_shape_reverse));
  auto broadcast_shape_size = x1_shape_.size() >= x2_shape_.size() ? x1_shape_.size() : x2_shape_.size();
  broadcast_x1_shape_.resize(broadcast_shape_size);
  broadcast_x2_shape_.resize(broadcast_shape_size);
  for (size_t i = 0; i < broadcast_shape_size; i++) {
    broadcast_x1_shape_[i] = i < x1_shape_reverse.size() ? x1_shape_reverse[i] : x2_shape_reverse[i];
    broadcast_x2_shape_[i] = i < x2_shape_reverse.size() ? x2_shape_reverse[i] : x1_shape_reverse[i];
  }
  std::reverse(broadcast_x1_shape_.begin(), broadcast_x1_shape_.end());
  std::reverse(broadcast_x2_shape_.begin(), broadcast_x2_shape_.end());
}

bool MatMulNPUOp::IsBatchMatMulSupport(const schema::Primitive *primitive,
                                       const std::vector<mindspore::MSTensor> &in_tensors) {
  /* The limitations on 'hiai::op::BatchMatMul':
   *  1. only supports three-dimension or four-dimension inputs, and the dimension must be the same.
   *  2. x1_shape[-1](after being transposed if 'transpose_a' is true) must match x2_shape[-2](after being transposed if
   * 'transpose_b' is true).
   *  3. 'transpose_a' must be false in current version(100.520.010.010).
   * */
  if (std::any_of(x1_shape_.begin(), x1_shape_.end(), [](int64_t size) { return size > BATCH_MATMUL_MAX_SHAPE; }) ||
      std::any_of(x2_shape_.begin(), x2_shape_.end(), [](int64_t size) { return size > BATCH_MATMUL_MAX_SHAPE; })) {
    MS_LOG(WARNING) << "The size of each input dim should be less than " << BATCH_MATMUL_MAX_SHAPE
                    << " in NPU op BatchMatMul";
    return false;
  }
  if (x1_shape_.size() > DIMENSION_4D || x2_shape_.size() > DIMENSION_4D) {
    MS_LOG(WARNING) << "NPU op BatchMatMul only supports three-dimension or four-dimension input.";
    return false;
  }
  if ((x1_shape_.size() != x2_shape_.size()) &&
      (std::all_of(in_tensors.begin(), in_tensors.begin() + MIN_MATMUL_INPUTS_NUMBER,
                   [](const MSTensor &in_tensor) { return !in_tensor.IsConst(); }))) {
    MS_LOG(WARNING) << "NPU op BatchMatMul only supports two inputs with the same dimension.";
    return false;
  }
  BroadCastInputsToSameDimension();
  auto matmul_prim = primitive->value_as_MatMulFusion();
  if (matmul_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for node:" << name_;
    return false;
  }
  auto transpose_a = matmul_prim->transpose_a();
  auto transpose_b = matmul_prim->transpose_b();
  if (transpose_a) {
    MS_LOG(WARNING) << "NPU op BatchMatMul only supports 'transpose_a' is false.";
    return false;
  }
  if (!transpose_b &&
      (broadcast_x1_shape_[broadcast_x1_shape_.size() - 1] != broadcast_x2_shape_[broadcast_x2_shape_.size() - 2])) {
    MS_LOG(WARNING) << "When both 'transpose_a' and 'transpose_b' are false, broadcast_x1_shape["
                    << broadcast_x1_shape_.size() - 1 << "] must match broadcast_x2_shape["
                    << broadcast_x2_shape_.size() - 2 << "], but gets "
                    << broadcast_x1_shape_[broadcast_x1_shape_.size() - 1] << " and "
                    << broadcast_x2_shape_[broadcast_x2_shape_.size() - 2] << " separately.";
    return false;
  } else if (transpose_b && (broadcast_x1_shape_[broadcast_x1_shape_.size() - 1] !=
                             broadcast_x2_shape_[broadcast_x2_shape_.size() - 1])) {
    MS_LOG(WARNING) << "When 'transpose_a' is false and 'transpose_b' is true, broadcast_x1_shape["
                    << broadcast_x1_shape_.size() - 1 << "] must match broadcast_x2_shape["
                    << broadcast_x2_shape_.size() - 1 << "], but gets "
                    << broadcast_x1_shape_[broadcast_x1_shape_.size() - 1] << " and "
                    << broadcast_x2_shape_[broadcast_x2_shape_.size() - 1] << " separately.";
    return false;
  } else {
    return true;
  }
}

int MatMulNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                           const std::vector<mindspore::MSTensor> &out_tensors) {
  // MatMulFusion can be mapped to either hiai::op::MatMul or hiai::op::BatchMatMul
  CHECK_LESS_RETURN(in_tensors.size(), MATMUL_INPUT_SIZE - 1);
  x1_shape_ = in_tensors.at(X1_INDEX).Shape();
  x2_shape_ = in_tensors.at(X2_INDEX).Shape();
  if (x1_shape_.size() > DIMENSION_2D || x2_shape_.size() > DIMENSION_2D) {
    use_batch_matmul_ = true;
    if (!IsBatchMatMulSupport(primitive, in_tensors)) {
      MS_LOG(WARNING) << "The node:" << name_ << " can not run in NPU op BatchMatMul.";
      return RET_NOT_SUPPORT;
    }
  } else {
    use_batch_matmul_ = false;
    if (!IsMatMulSupport(primitive)) {
      MS_LOG(WARNING) << "The node:" << name_ << "can not run in NPU op MatMul.";
      return RET_NOT_SUPPORT;
    }
  }
  if (in_tensors.size() == MATMUL_INPUT_SIZE) {
    if (in_tensors.at(BIAS_INDEX).Shape().size() != 1) {
      MS_LOG(WARNING) << "Only support bias dimension is 1 in node:" << name_;
      return RET_NOT_SUPPORT;
    }
  }
  return RET_OK;
}

int MatMulNPUOp::SetActivation(const ge::Operator *input) {
  act_op_->set_input_x(*input);
  auto act_mode = ConverterToNPUActivationMode(act_type_);
  if (act_mode == ACTIVATION_INVALID) {
    MS_LOG(ERROR) << "Unsupported activation type for matmul op " << name_;
    return RET_ERROR;
  }
  act_op_->set_attr_mode(act_mode);
  return RET_OK;
}

int MatMulNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                      const std::vector<mindspore::MSTensor> &out_tensors) {
  auto matmul_prim = primitive->value_as_MatMulFusion();
  if (matmul_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for op ." << name_;
    return RET_ERROR;
  }
  if (use_batch_matmul_) {
    batch_matmul_ = new (std::nothrow) hiai::op::BatchMatMul(name_);
    if (batch_matmul_ == nullptr) {
      MS_LOG(ERROR) << "New batch_matmul npu operator for op " << name_ << " failed.";
      return RET_ERROR;
    }
    batch_matmul_->set_attr_adj_x1(matmul_prim->transpose_a());
    batch_matmul_->set_attr_adj_x2(matmul_prim->transpose_b());
    actual_matmul_ = batch_matmul_;
  } else {
    matmul_ = new (std::nothrow) hiai::op::MatMul(name_);
    if (matmul_ == nullptr) {
      MS_LOG(ERROR) << "New matmul npu operator for op " << name_ << " failed.";
      return RET_ERROR;
    }
    matmul_->set_attr_transpose_x1(matmul_prim->transpose_a());
    matmul_->set_attr_transpose_x2(matmul_prim->transpose_b());
    actual_matmul_ = matmul_;
  }

  if (in_tensors.size() == MATMUL_INPUT_SIZE) {
    has_bias_ = true;
    add_op_ = new (std::nothrow) hiai::op::Add(name_ + "_add");
    if (add_op_ == nullptr) {
      MS_LOG(ERROR) << "new add op failed.";
      return RET_ERROR;
    }
  }

  act_type_ = matmul_prim->activation_type();
  if (act_type_ != schema::ActivationType_NO_ACTIVATION) {
    act_op_ = new (std::nothrow) hiai::op::Activation(name_ + "_act");
    if (act_op_ == nullptr) {
      MS_LOG(ERROR) << "New activation npu operator for op " << name_ << " failed.";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

int MatMulNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                              const std::vector<mindspore::MSTensor> &out_tensors,
                              const std::vector<ge::Operator *> &npu_inputs) {
  CHECK_LESS_RETURN(npu_inputs.size(), MATMUL_INPUT_SIZE - 1);
  if (use_batch_matmul_) {
    if (in_tensors.at(X1_INDEX).IsConst()) {
      const_input_ = CreateConstNPUOpWithBroadCast(in_tensors.at(X1_INDEX), broadcast_x1_shape_);
      if (const_input_ == nullptr) {
        MS_LOG(ERROR) << "Create NPU op Const with broadcast Tensor:" << in_tensors.at(X1_INDEX).Name() << " failed.";
        return RET_ERROR;
      }
      batch_matmul_->set_input_x1(*const_input_);
    } else {
      batch_matmul_->set_input_x1(*npu_inputs[0]);
    }
    if (in_tensors.at(X2_INDEX).IsConst()) {
      const_input_ = CreateConstNPUOpWithBroadCast(in_tensors.at(X2_INDEX), broadcast_x2_shape_);
      if (const_input_ == nullptr) {
        MS_LOG(ERROR) << "Create NPU op Const with broadcast Tensor:" << in_tensors.at(X2_INDEX).Name() << " failed.";
        return RET_ERROR;
      }
      batch_matmul_->set_input_x2(*const_input_);
    } else {
      batch_matmul_->set_input_x2(*npu_inputs[1]);
    }
  } else {
    matmul_->set_input_x1(*npu_inputs[0]);
    matmul_->set_input_x2(*npu_inputs[1]);
  }
  if (has_bias_) {
    add_op_->set_input_x1(*actual_matmul_);
    bias_ = new (std::nothrow) hiai::op::Const(name_ + "_bias");
    if (bias_ == nullptr) {
      MS_LOG(ERROR) << "New bias const failed in node:" << name_;
      return RET_ERROR;
    }
    auto bias_tensor = in_tensors.at(BIAS_INDEX);
    auto bias_shape = bias_tensor.Shape();
    auto out_tensor = out_tensors.at(0);
    if (use_batch_matmul_) {
      auto broadcast_bias_shape = out_tensor.Shape();
      bias_ = CreateConstNPUOpWithBroadCast(bias_tensor, broadcast_bias_shape);
      if (bias_ == nullptr) {
        MS_LOG(ERROR) << "CreateConstNPUOpWithBroadCast failed for Tensor: " << bias_tensor.Name();
        return RET_ERROR;
      }
    } else {
      auto bias_ge_tensor = ConverterToNPUTensor(bias_tensor);
      if (bias_ge_tensor == nullptr) {
        MS_LOG(ERROR) << "Convert Tensor:" << bias_tensor.Name() << " failed.";
        return RET_ERROR;
      }
      ge::TensorDesc bias_tensor_desc(ConverterToNPUShape({1, bias_shape[0]}));
      bias_ge_tensor->SetTensorDesc(bias_tensor_desc);
      bias_->set_attr_value(bias_ge_tensor);
    }
    add_op_->set_input_x2(*bias_);
  }
  if (act_type_ != schema::ActivationType_NO_ACTIVATION) {
    int ret = RET_ERROR;
    if (has_bias_) {
      ret = SetActivation(add_op_);
    } else {
      ret = SetActivation(actual_matmul_);
    }
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "New activation npu operator for op " << name_ << " failed.";
      return ret;
    }
  }
  return RET_OK;
}

hiai::op::Const *MatMulNPUOp::CreateConstNPUOpWithBroadCast(const MSTensor &in_tensor,
                                                            const std::vector<int64_t> &broadcast_shape) {
  auto broadcast_tensor =
    MSTensor::CreateTensor(in_tensor.Name() + "_broadcast", in_tensor.DataType(), broadcast_shape, nullptr, 0);
  if (broadcast_tensor == nullptr) {
    MS_LOG(ERROR) << "Create BroadCast Tensor: " << in_tensor.Name() + "_broadcast failed in node:" << name_;
    return nullptr;
  }
  BroadcastShapeInfo broadcast_shape_info;
  broadcast_shape_info.input_shape_size_ = static_cast<int>(in_tensor.Shape().size());
  broadcast_shape_info.output_shape_size_ = static_cast<int>(broadcast_shape.size());
  for (int i = 0; i < broadcast_shape_info.input_shape_size_; i++) {
    broadcast_shape_info.input_shape_[i] = static_cast<int>(in_tensor.Shape()[i]);
  }
  for (int i = 0; i < broadcast_shape_info.output_shape_size_; i++) {
    broadcast_shape_info.output_shape_[i] = static_cast<int>(broadcast_shape[i]);
  }
  if (in_tensor.DataType() == DataType::kNumberTypeFloat64 || in_tensor.DataType() == DataType::kNumberTypeInt64 ||
      in_tensor.DataType() == DataType::kNumberTypeUInt64) {
    if (BroadcastToSize64(in_tensor.Data().get(), &broadcast_shape_info, broadcast_tensor->MutableData()) != NNACL_OK) {
      MS_LOG(ERROR) << "BroadcastToSize64 failed in Tensor: " << in_tensor.Name();
      return nullptr;
    }
  } else if (in_tensor.DataType() == DataType::kNumberTypeFloat32 ||
             in_tensor.DataType() == DataType::kNumberTypeInt32 ||
             in_tensor.DataType() == DataType::kNumberTypeUInt32) {
    if (BroadcastToSize32(in_tensor.Data().get(), &broadcast_shape_info, broadcast_tensor->MutableData()) != NNACL_OK) {
      MS_LOG(ERROR) << "BroadcastToSize32 failed in Tensor: " << in_tensor.Name();
      return nullptr;
    }
  } else if (in_tensor.DataType() == DataType::kNumberTypeFloat16 ||
             in_tensor.DataType() == DataType::kNumberTypeInt16 ||
             in_tensor.DataType() == DataType::kNumberTypeUInt16) {
    if (BroadcastToSize16(in_tensor.Data().get(), &broadcast_shape_info, broadcast_tensor->MutableData()) != NNACL_OK) {
      MS_LOG(ERROR) << "BroadcastToSize16 failed in Tensor: " << in_tensor.Name();
      return nullptr;
    }
  } else {
    MS_LOG(ERROR) << "Unsupported data type: " << static_cast<int>(in_tensor.DataType())
                  << " to be broadcast in Tensor: " << in_tensor.Name();
    return nullptr;
  }
  auto const_tensor = ConverterToNPUTensor(*broadcast_tensor);
  if (const_tensor == nullptr) {
    MS_LOG(ERROR) << "Convert input[" << in_tensor.Name() << "] to NPU Tensor failed in node: " << name_;
    return nullptr;
  }
  auto const_input = new (std::nothrow) hiai::op::Const(name_ + in_tensor.Name());
  if (const_input == nullptr) {
    MS_LOG(ERROR) << "New Const Input NPU op failed in Tensor: " << in_tensor.Name();
    return nullptr;
  }
  const_input->set_attr_value(const_tensor);
  return const_input;
}

ge::Operator *MatMulNPUOp::GetNPUOp() {
  if (act_type_ == schema::ActivationType_NO_ACTIVATION) {
    if (has_bias_) {
      return add_op_;
    }
    return actual_matmul_;
  } else {
    return act_op_;
  }
}

MatMulNPUOp::~MatMulNPUOp() {
  if (actual_matmul_ != nullptr) {
    delete actual_matmul_;
    actual_matmul_ = nullptr;
  }
  if (const_input_ != nullptr) {
    delete const_input_;
    const_input_ = nullptr;
  }
  if (add_op_ != nullptr) {
    delete add_op_;
    add_op_ = nullptr;
  }
  if (bias_ != nullptr) {
    delete bias_;
    bias_ = nullptr;
  }
  if (act_op_ != nullptr) {
    delete act_op_;
    act_op_ = nullptr;
  }
}
}  // namespace mindspore::lite
