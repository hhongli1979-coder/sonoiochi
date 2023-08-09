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

#include "src/litert/delegate/npu/op/layer_norm_npu.h"
#include "src/litert/delegate/npu/npu_converter_utils.h"

namespace mindspore::lite {
constexpr int X_INDEX = 0;
constexpr int GAMMA_INDEX = 1;
constexpr int BETA_INDEX = 2;
constexpr size_t INPUTS_NUMBER = 3;
constexpr size_t OUTPUTS_NUMBER = 1;

int LayerNormNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                              const std::vector<mindspore::MSTensor> &out_tensors) {
  /**
   * Limitations from HIAI API
   * 1. Support 2D - 4D input tensor
   * 2. Attributes `begin_norm_axis` and `begin_param_axis` is 1, other values do not take effect.
   */
  if (in_tensors.size() != INPUTS_NUMBER) {
    MS_LOG(ERROR) << "LayerNorm NPU supports " << INPUTS_NUMBER << " inputs, but gets " << in_tensors.size();
    return RET_ERROR;
  }
  x_shape_ = in_tensors.at(X_INDEX).Shape();
  if (x_shape_.size() < DIMENSION_2D || x_shape_.size() > DIMENSION_4D) {
    MS_LOG(ERROR) << "Layer norm NPU supports x whose rank is in rank from " << DIMENSION_2D << " to " << DIMENSION_4D
                  << ", but gets " << x_shape_.size();
    return RET_NOT_SUPPORT;
  }
  auto layer_norm_prim = primitive->value_as_LayerNormFusion();
  if (layer_norm_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for op " << name_;
    return RET_ERROR;
  }
  auto begin_norm_axis = layer_norm_prim->begin_norm_axis();
  auto begin_params_axis = layer_norm_prim->begin_params_axis();
  begin_norm_axis = begin_norm_axis < 0 ? x_shape_.size() + begin_norm_axis : begin_norm_axis;
  begin_params_axis = begin_params_axis < 0 ? x_shape_.size() + begin_params_axis : begin_params_axis;
  // MSTensor format is NHWC, while NPU Tensor format is NCHW.
  if (begin_norm_axis != x_shape_.size() - 1 || begin_params_axis != x_shape_.size() - 1) {
    MS_LOG(ERROR) << "Layer norm NPU operator only supports `begin_norm_axis` and `begin_params_axis` are 1.";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int LayerNormNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                         const std::vector<mindspore::MSTensor> &out_tensors) {
  layer_norm_ = new (std::nothrow) hiai::op::LayerNorm(name_);
  if (layer_norm_ == nullptr) {
    MS_LOG(ERROR) << "New layer norm npu operator for op: " << name_ << " failed.";
    return RET_ERROR;
  }
  if (in_tensors.size() != INPUTS_NUMBER) {
    MS_LOG(ERROR) << "Layer norm npu supports " << INPUTS_NUMBER << " inputs, but gets " << in_tensors.size();
    return RET_ERROR;
  }
  if (out_tensors.size() != OUTPUTS_NUMBER) {
    MS_LOG(ERROR) << "Layer norm npu supports " << OUTPUTS_NUMBER << " outputs, but gets " << out_tensors.size();
    return RET_ERROR;
  }
  auto layer_norm_prim = primitive->value_as_LayerNormFusion();
  if (layer_norm_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for op " << name_;
    return RET_ERROR;
  }
  layer_norm_->set_attr_epsilon(layer_norm_prim->epsilon());
  return RET_OK;
}

std::vector<int64_t> LayerNormNPUOp::BroadCastWeightShape(const std::vector<int64_t> &weight_shape) {
  std::vector<int64_t> broadcast_weight_shape;
  switch (x_shape_.size()) {
    case DIMENSION_2D:
      broadcast_weight_shape = {1, weight_shape[0]};
      break;
    case DIMENSION_3D:
      broadcast_weight_shape = {1, weight_shape[0], 1};
      break;
    case DIMENSION_4D:
      broadcast_weight_shape = {1, weight_shape[0], 1, 1};
      break;
    default:
      MS_LOG(ERROR) << "Invalid x_shape in node: " << name_;
  }
  return broadcast_weight_shape;
}

int LayerNormNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                                 const std::vector<mindspore::MSTensor> &out_tensors,
                                 const std::vector<ge::Operator *> &npu_inputs) {
  layer_norm_->set_input_x(*npu_inputs[0]);
  auto gamma_shape = in_tensors.at(GAMMA_INDEX).Shape();
  if (gamma_shape.size() != DIMENSION_1D) {
    MS_LOG(ERROR) << "Invalid gamma shape for node: " << name_ << " with shape: " << gamma_shape;
    return RET_ERROR;
  }
  auto broadcast_gamma_shape = BroadCastWeightShape(gamma_shape);
  if (broadcast_gamma_shape.empty()) {
    MS_LOG(ERROR) << "Invalid gamma shape in node: " << name_;
    return RET_ERROR;
  }
  auto gamma_tensor = ConverterToNPUTensor(in_tensors.at(GAMMA_INDEX));
  if (gamma_tensor == nullptr) {
    MS_LOG(ERROR) << "Get Gamma tensor failed in node: " << name_;
    return RET_ERROR;
  }
  gamma_tensor->SetTensorDesc(ge::TensorDesc(ConverterToNPUShape(broadcast_gamma_shape)));
  gamma_ = new (std::nothrow) hiai::op::Const(name_ + "_gamma");
  if (gamma_ == nullptr) {
    MS_LOG(ERROR) << "New Const NPU Gamma tensor failed in node: " << name_;
    return RET_ERROR;
  }
  gamma_->set_attr_value(gamma_tensor);
  layer_norm_->set_input_gamma(*gamma_);

  auto beta_shape = in_tensors.at(BETA_INDEX).Shape();
  if (beta_shape.size() != DIMENSION_1D) {
    MS_LOG(ERROR) << "Invalid beta shape for node: " << name_ << " with shape: " << beta_shape;
    return RET_ERROR;
  }
  auto broadcast_beta_shape = BroadCastWeightShape(beta_shape);
  if (broadcast_beta_shape.empty()) {
    MS_LOG(ERROR) << "Invalid beta shape in node: " << name_;
    return RET_ERROR;
  }
  auto beta_tensor = ConverterToNPUTensor(in_tensors.at(BETA_INDEX));
  if (beta_tensor == nullptr) {
    MS_LOG(ERROR) << "Get beta_tensor failed in node: " << name_;
    return RET_ERROR;
  }
  beta_tensor->SetTensorDesc(ge::TensorDesc(ConverterToNPUShape(broadcast_beta_shape)));
  beta_ = new (std::nothrow) hiai::op::Const(name_ + "_beta");
  if (beta_ == nullptr) {
    MS_LOG(ERROR) << "New Const NPU Beta tensor failed in node: " << name_;
    return RET_ERROR;
  }
  beta_->set_attr_value(beta_tensor);
  layer_norm_->set_input_beta(*beta_);
  return RET_OK;
}

ge::Operator *LayerNormNPUOp::GetNPUOp() { return layer_norm_; }

LayerNormNPUOp::~LayerNormNPUOp() {
  if (layer_norm_ != nullptr) {
    delete layer_norm_;
    layer_norm_ = nullptr;
  }
  if (gamma_ != nullptr) {
    delete gamma_;
    gamma_ = nullptr;
  }
  if (beta_ != nullptr) {
    delete beta_;
    beta_ = nullptr;
  }
}
}  // namespace mindspore::lite
