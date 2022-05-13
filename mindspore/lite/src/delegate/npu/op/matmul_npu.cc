/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "src/delegate/npu/op/matmul_npu.h"
#include "src/delegate/npu/npu_converter_utils.h"
namespace mindspore {
constexpr int BIAS_INDEX = 2;
constexpr int MATMUL_COMMON_DIM = 2;
constexpr int BATCH_MATMUL_MAX_SHAPE = 1024;

int MatMulNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                           const std::vector<mindspore::MSTensor> &out_tensors) {
  MS_CHECK_TRUE_RET(in_tensors.size() >= kInputSize1, RET_ERROR);
  if (in_tensors.front().Shape().size() > MATMUL_COMMON_DIM || in_tensors.at(1).Shape().size() > MATMUL_COMMON_DIM) {
    // The size of each input dim should be less than 1024 in batchmatmul, whose input dim exceeds 2.
    bool is_exceed_dim = std::any_of(in_tensors.begin(), in_tensors.begin() + 1, [](const MSTensor &input) {
      return std::any_of(input.Shape().begin(), input.Shape().end(),
                         [](int64_t size) { return size > BATCH_MATMUL_MAX_SHAPE; });
    });
    if (is_exceed_dim) {
      return RET_NOT_SUPPORT;
    }
  }
  if (in_tensors.size() == kInputSize2 && in_tensors.at(BIAS_INDEX).Shape().size() != 1 &&
      in_tensors.at(BIAS_INDEX).Shape() != out_tensors.front().Shape()) {
    MS_LOG(ERROR) << "NPU MatMul op only support scalar bias and bias with same shape as output for now.";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int MatMulNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                      const std::vector<mindspore::MSTensor> &out_tensors) {
  matmul_ = new (std::nothrow) hiai::op::MatMul(name_);
  if (matmul_ == nullptr) {
    MS_LOG(ERROR) << "New matmul npu operator for op " << name_ << " failed.";
    return RET_ERROR;
  }
  op_buffer_.emplace_back(matmul_);
  auto matmul_prim = primitive->value_as_MatMulFusion();
  if (matmul_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for op ." << name_;
    return RET_ERROR;
  }
  act_type_ = matmul_prim->activation_type();
  matmul_->set_attr_transpose_x1(matmul_prim->transpose_a());
  matmul_->set_attr_transpose_x2(matmul_prim->transpose_b());

  auto input_shape_a = in_tensors.at(0).Shape();
  auto input_shape_b = in_tensors.at(1).Shape();
  auto output_shape = out_tensors.at(0).Shape();
  need_expand_a_ = input_shape_a.size() < NPU_SHAPE_SIZE;
  need_expand_b_ = input_shape_b.size() < NPU_SHAPE_SIZE;
  need_output_restore_ = output_shape.size() != NPU_SHAPE_SIZE;
  if (need_output_restore_) {
    // restore the origin shape after expanding
    out_reshape_ = ManuallyExpandDims(matmul_, output_shape, name_ + "_restore");
    if (out_reshape_ == nullptr) {
      MS_LOG(ERROR) << "New Reshape npu operator for op " << name_ << "_restore failed.";
      return RET_ERROR;
    }
  }

  if (in_tensors.size() == kInputSize2) {
    has_bias_ = true;
    add_ = new (std::nothrow) hiai::op::Add(name_ + "_add");
    if (add_ == nullptr) {
      MS_LOG(ERROR) << "new add op failed.";
      return RET_ERROR;
    }
    op_buffer_.emplace_back(add_);
  }

  if (act_type_ != schema::ActivationType_NO_ACTIVATION) {
    act_ = new (std::nothrow) hiai::op::Activation(name_ + "_act");
    if (act_ == nullptr) {
      MS_LOG(ERROR) << "New activation npu operator for op " << name_ << " failed.";
      return RET_ERROR;
    }
    op_buffer_.emplace_back(act_);
  }
  return RET_OK;
}

ge::Operator *MatMulNPUOp::GetNPUOp() {
  if (act_type_ != schema::ActivationType_NO_ACTIVATION) {
    return act_;
  } else if (has_bias_) {
    return add_;
  } else if (need_output_restore_) {
    return out_reshape_;
  } else {
    return matmul_;
  }
}

int MatMulNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                              const std::vector<mindspore::MSTensor> &out_tensors,
                              const std::vector<ge::Operator *> &npu_inputs) {
  auto ret = Adopt4DMatMul(npu_inputs, in_tensors, out_tensors);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Adopt 4D Scale op failed, op name: " << name_;
    return RET_ERROR;
  }

  if (has_bias_) {
    ge::Operator *add_input = matmul_;
    if (need_output_restore_) {
      add_input = out_reshape_;
    }
    add_->set_input_x1(*add_input);
    auto actual_bias = npu_inputs.at(BIAS_INDEX);
    auto bias_shape = in_tensors[BIAS_INDEX].Shape();
    auto bias_dims = bias_shape.size();
    auto output_dims = out_tensors[0].Shape().size();
    if (bias_dims == DIMENSION_1D) {
      auto bias_tensor = ConverterToNPUTensor(in_tensors[BIAS_INDEX]);
      if (bias_tensor == nullptr) {
        MS_LOG(ERROR) << "Get bias_tensor failed.";
        return RET_ERROR;
      }
      std::vector<int64_t> valid_shape(output_dims, 1);
      valid_shape[output_dims - 1] = bias_shape[0];
      ge::TensorDesc bias_tensor_desc(ge::Shape({valid_shape}));
      bias_tensor->SetTensorDesc(bias_tensor_desc);
      bias_ = new (std::nothrow) hiai::op::Const(name_ + "_bias");
      if (bias_ == nullptr) {
        MS_LOG(ERROR) << "new bias const failed.";
        return RET_ERROR;
      }
      op_buffer_.emplace_back(bias_);
      bias_->set_attr_value(bias_tensor);
      actual_bias = bias_;
    }
    add_->set_input_x2(*actual_bias);
  }

  if (act_type_ != schema::ActivationType_NO_ACTIVATION) {
    ret = SetActivation();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Set Activation failed, op name: " << name_;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int MatMulNPUOp::SetActivation() {
  ge::Operator *act_input = nullptr;
  if (has_bias_) {
    act_input = add_;
  } else if (need_output_restore_) {
    act_input = out_reshape_;
  } else {
    act_input = matmul_;
  }
  MS_CHECK_TRUE_MSG(act_input != nullptr, RET_ERROR, "MatMul activation input is nullptr.");
  act_->set_input_x(*act_input);
  auto act_mode = ConverterToNPUActivationMode(act_type_);
  if (act_mode == ACTIVATION_INVALID) {
    MS_LOG(ERROR) << "Unsupported activation type for MatMul op " << name_;
    return RET_ERROR;
  }
  act_->set_attr_mode(act_mode);
  return RET_OK;
}

std::vector<int64_t> Get4DMatMulShape(std::vector<int64_t> org_shape) {
  auto org_dims = org_shape.size();
  auto dst_shape = org_shape;
  if (org_dims == MATMUL_COMMON_DIM) {
    dst_shape.insert(dst_shape.begin(), DIMENSION_2D, 1);
  } else if (org_dims == DIMENSION_3D) {
    dst_shape.insert(dst_shape.begin() + 1, 1);
  }
  return dst_shape;
}

int MatMulNPUOp::Adopt4DMatMul(const std::vector<ge::Operator *> &npu_inputs,
                               const std::vector<mindspore::MSTensor> &in_tensors,
                               const std::vector<mindspore::MSTensor> &out_tensors) {
  MS_ASSERT(matmul_ != nullptr);
  // handle input
  auto org_input_a = in_tensors.at(0);
  auto org_input_b = in_tensors.at(1);
  auto actual_input_a = npu_inputs.at(0);
  auto actual_input_b = npu_inputs.at(1);
  auto actual_input_shape_a = Get4DMatMulShape(org_input_a.Shape());
  auto actual_input_shape_b = Get4DMatMulShape(org_input_b.Shape());
  if (need_expand_a_) {
    // reshape input a
    actual_input_a = ManuallyExpandDims(npu_inputs.at(0), actual_input_shape_a, name_ + "_expand_input_a");
    if (actual_input_a == nullptr) {
      MS_LOG(ERROR) << "Change MatMul op input_a dims failed.";
      return RET_ERROR;
    }
  }
  if (need_expand_b_) {
    // reshape input b
    actual_input_b = ManuallyExpandDims(npu_inputs.at(1), actual_input_shape_b, name_ + "_expand_input_b");
    if (actual_input_b == nullptr) {
      MS_LOG(ERROR) << "Change MatMul op input_b dims failed.";
      return RET_ERROR;
    }
  }
  // manually broadcast two inputs
  auto actual_inputs = ManuallyBroadcast({actual_input_a, actual_input_b}, {actual_input_shape_a, actual_input_shape_b},
                                         true, name_ + "_broadcast");
  if (actual_inputs.empty()) {
    MS_LOG(ERROR) << "Manually broadcast MatMul's inputs failed.";
    return RET_ERROR;
  }
  matmul_->set_input_x1(*actual_inputs[0]);
  matmul_->set_input_x2(*actual_inputs[1]);
  return RET_OK;
}
}  // namespace mindspore
