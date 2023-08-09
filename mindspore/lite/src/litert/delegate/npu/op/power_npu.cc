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

#include "src/litert/delegate/npu/op/power_npu.h"
#include "src/litert/delegate/npu/npu_converter_utils.h"

namespace mindspore::lite {
constexpr size_t INPUTS_NUMBER = 2;
constexpr size_t POWER_INDEX = 1;
constexpr float DEFAULT_SCALE = 1;
constexpr float DEFAULT_SHIFT = 0;
int PowerNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                          const std::vector<mindspore::MSTensor> &out_tensors) {
  /* There are two kinds of hiai op to match PowFusion in MindSpore:
   * 1. hiai::op::Power has one input 'x'(hiai::op::Data), three attributes 'scale'(float), 'shift'(float) and
   * 'power'(float).
   * 2. hiai::op::Pow has two inputs 'x1'(hiai::op::Data) and 'x2'(hiai::op::Data).
   * While the PowFusion in MindSpore has two inputs 'x1'(Tensor) and 'x2'(Tensor), two attributes 'scale'(float) and
   * 'shift'(float).
   * So, if 'x2' has more than one element and 'scale' is not 1 or 'shift' is not 0, the PowFusion can not run in NPU
   * op.
   * */
  if (in_tensors.size() != INPUTS_NUMBER) {
    MS_LOG(ERROR) << "The node: " << name_ << " supports " << INPUTS_NUMBER << " inputs, but gets "
                  << in_tensors.size();
    return RET_ERROR;
  }
  auto pow_prim = primitive->value_as_PowFusion();
  if (pow_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for op: " << name_;
    return RET_ERROR;
  }
  scale_ = pow_prim->scale();
  shift_ = pow_prim->shift();
  auto power_tensor = in_tensors.at(POWER_INDEX);
  if (power_tensor.ElementNum() > 1) {
    use_power_ = false;
    if (scale_ != DEFAULT_SCALE || shift_ != DEFAULT_SHIFT) {
      MS_LOG(WARNING) << "NPU op Pow only supports scale is " << DEFAULT_SCALE << " and shift is " << DEFAULT_SHIFT
                      << ", but gets scale: " << scale_ << " and shift: " << shift_ << " in node: " << name_;
      return RET_NOT_SUPPORT;
    }
  } else {
    use_power_ = true;
  }
  return RET_OK;
}

int PowerNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                     const std::vector<mindspore::MSTensor> &out_tensors) {
  if (!use_power_) {
    pow_ = new (std::nothrow) hiai::op::Pow(name_);
    if (pow_ == nullptr) {
      MS_LOG(ERROR) << "New Pow Npu operator for node:" << name_ << " failed.";
      return RET_ERROR;
    }
  } else {
    power_ = new (std::nothrow) hiai::op::Power(name_);
    if (power_ == nullptr) {
      MS_LOG(ERROR) << "New Power Npu operator for node:" << name_ << " failed.";
      return RET_ERROR;
    }
    power_->set_attr_scale(scale_);
    power_->set_attr_shift(shift_);
  }
  return RET_OK;
}

int PowerNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                             const std::vector<mindspore::MSTensor> &out_tensors,
                             const std::vector<ge::Operator *> &npu_inputs) {
  if (!use_power_) {
    pow_->set_input_x1(*npu_inputs[0]);
    pow_->set_input_x2(*npu_inputs[1]);
  } else {
    power_->set_input_x(*npu_inputs[0]);
    auto power_tensor = in_tensors.at(POWER_INDEX);
    float power_value = 0;
    switch (power_tensor.DataType()) {
      case DataType::kNumberTypeFloat32:
        power_value = reinterpret_cast<float *>(power_tensor.MutableData())[0];
        break;
      case DataType::kNumberTypeFloat16:
        power_value = static_cast<float>(reinterpret_cast<float16_t *>(power_tensor.MutableData())[0]);
        break;
      default:
        MS_LOG(ERROR) << "Unsupported DataType for Power value in node:" << name_;
        return RET_ERROR;
    }
    power_->set_attr_power(power_value);
  }
  return RET_OK;
}

ge::Operator *PowerNPUOp::GetNPUOp() {
  if (!use_power_) {
    return this->pow_;
  }
  return this->power_;
}

PowerNPUOp::~PowerNPUOp() {
  if (power_ != nullptr) {
    delete power_;
    power_ = nullptr;
  }
  if (pow_ != nullptr) {
    delete pow_;
    pow_ = nullptr;
  }
}
}  // namespace mindspore::lite
