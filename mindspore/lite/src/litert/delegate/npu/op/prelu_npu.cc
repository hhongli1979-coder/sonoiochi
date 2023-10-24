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

#include "src/litert/delegate/npu/op/prelu_npu.h"
#include "src/litert/delegate/npu/npu_converter_utils.h"

namespace mindspore::lite {
constexpr size_t INPUTS_NUMBER = 2;
constexpr size_t WEIGHT_INDEX = 1;
constexpr auto GE_PRELU_MODE = 5;
int PReLuNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                          const std::vector<mindspore::MSTensor> &out_tensors) {
  /* PReLu is different between MindSpore and HIAI NPU.
   * Not all PReLu in mindspore can run in hiai npu.
   * Differences:
   *  For MindSpore, the input number is 2, one is input(Tensor), the other is weight(Tensor).
   *  For HIAI NPU, the input number is 1, and has one attr. The input is hiai::op::Data and the attr is float.
   *
   * So, if the weight has one value, the MindSpore PReLU can run in hiai::op::Activation with attr_mode(5).
   * */
  if (in_tensors.size() != INPUTS_NUMBER) {
    MS_LOG(ERROR) << "The input number is expected to be " << INPUTS_NUMBER << ", but gets " << in_tensors.size()
                  << " in node:" << name_;
    return RET_ERROR;
  }
  auto weight_tensor = in_tensors.at(WEIGHT_INDEX);
  if (weight_tensor.ElementNum() > 1) {
    MS_LOG(WARNING) << "The weight tensor has more than one value, the node:" << name_ << " can not run in NPU op.";
    return RET_NOT_SUPPORT;
  }
  switch (weight_tensor.DataType()) {
    case DataType::kNumberTypeFloat16:
      negative_slop_ = static_cast<float>(reinterpret_cast<float16_t *>(weight_tensor.MutableData())[0]);
      break;
    case DataType::kNumberTypeFloat32:
      negative_slop_ = reinterpret_cast<float *>(weight_tensor.MutableData())[0];
      break;
    default:
      MS_LOG(WARNING) << "Unsupported DataType of weight in node:" << name_;
      return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int PReLuNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                     const std::vector<mindspore::MSTensor> &out_tensors) {
  act_ = new (std::nothrow) hiai::op::Activation(name_);
  if (act_ == nullptr) {
    MS_LOG(ERROR) << "New Activation Npu operator for node:" << name_ << " failed.";
    return RET_ERROR;
  }
  act_->set_attr_mode(GE_PRELU_MODE);
  act_->set_attr_negative_slope(negative_slop_);
  return RET_OK;
}

int PReLuNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                             const std::vector<mindspore::MSTensor> &out_tensors,
                             const std::vector<ge::Operator *> &npu_inputs) {
  act_->set_input_x(*npu_inputs[0]);
  return RET_OK;
}

ge::Operator *PReLuNPUOp::GetNPUOp() { return this->act_; }

PReLuNPUOp::~PReLuNPUOp() {
  if (act_ != nullptr) {
    delete act_;
    act_ = nullptr;
  }
}
}  // namespace mindspore::lite
