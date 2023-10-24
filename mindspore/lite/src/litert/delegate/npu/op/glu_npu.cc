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

#include "src/litert/delegate/npu/op/glu_npu.h"
#include "src/litert/delegate/npu/npu_converter_utils.h"
#include "src/litert/delegate/delegate_utils.h"

namespace mindspore::lite {
constexpr size_t INPUTS_NUMBER = 1;
constexpr size_t OUTPUTS_NUMBER = 1;
int GluNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                        const std::vector<mindspore::MSTensor> &out_tensors) {
  return RET_OK;
}

int GluNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                   const std::vector<mindspore::MSTensor> &out_tensors) {
  /*
   * No direct Glu NPU op.
   * Glu can be combined with `Split`, `Mul` and `Sigmoid`.
   * Given that Glu(axis)(x),
   *   input: x, with shape (A, B, ...)
   *   attribute: axis. Meaning that the axis sliced.
   *
   *   output: y, with shape (a, b, ...) where a = A / 2 if axis == index of A else a = A, where other Dimensions are
   *           same.
   * Formula:
   *   Given that axis = 1, the shape of x is (1, 2, 3, 4),
   *   y = x[:, 0, :, :] * sigmoid(x[:, 1, :, :]), with shape (1, 1, 3, 4).
   * */
  if (in_tensors.size() != INPUTS_NUMBER) {
    MS_LOG(ERROR) << "Inputs number for GLU should be " << INPUTS_NUMBER << ", but gets " << in_tensors.size();
    return RET_ERROR;
  }
  if (out_tensors.size() != OUTPUTS_NUMBER) {
    MS_LOG(ERROR) << "Outputs number for GLU should be " << OUTPUTS_NUMBER << ", but gets " << out_tensors.size();
    return RET_ERROR;
  }
  auto x = in_tensors.front();
  auto glu_prim = primitive->value_as_GLU();
  if (glu_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for node: " << name_;
    return RET_ERROR;
  }
  auto axis_prim = static_cast<int32_t>(glu_prim->axis());
  axis_ = axis_prim >= 0 ? axis_prim : axis_prim + static_cast<int32_t>(x.Shape().size());
  if (axis_ < 0) {
    MS_LOG(ERROR) << "The axis is illegal.";
    return RET_ERROR;
  }
  if (x.Shape()[axis_] % 2 != 0) {
    MS_LOG(ERROR) << "The shape in " << axis_ << " should be divided by 2 with no remainder, but gets "
                  << x.Shape()[axis_];
    return RET_ERROR;
  }

  split_ = new (std::nothrow) hiai::op::SplitD(name_ + "_split");
  if (split_ == nullptr) {
    MS_LOG(ERROR) << "New Split NPU operator for node: " << name_ << " failed.";
    return RET_ERROR;
  }
  split_->create_dynamic_output_y(2);
  split_->set_attr_num_split(2);
  mul_ = new (std::nothrow) hiai::op::Mul(name_ + "_mul");
  if (mul_ == nullptr) {
    MS_LOG(ERROR) << "New Mul NPU operator for node: " << name_ << " failed.";
    return RET_ERROR;
  }
  act_ = new (std::nothrow) hiai::op::Activation(name_ + "_sigmoid");
  if (act_ == nullptr) {
    MS_LOG(ERROR) << "New Sigmoid NPU operator for node: " << name_ << " failed.";
    return RET_ERROR;
  }
  auto real_act_type = schema::ActivationType_SIGMOID;
  auto act_mode = ConverterToNPUActivationMode(real_act_type);
  act_->set_attr_mode(act_mode);
  return RET_OK;
}

int GluNPUOp::HandleAxisAndConstantInputs(std::vector<mindspore::MSTensor *> *all_tensors) {
  axis_ = TransFormAxis(axis_);
  if (axis_ == NCHW_INVALID) {
    MS_LOG(ERROR) << "Transform axis for " << name_ << " failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GluNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                           const std::vector<mindspore::MSTensor> &out_tensors,
                           const std::vector<ge::Operator *> &npu_inputs) {
  split_->set_input_x(*npu_inputs[0]);
  split_->set_attr_split_dim(axis_);
  act_->SetInput(0, *split_, 1);
  mul_->SetInput(0, *split_, 0);
  mul_->set_input_x2(*act_);
  return RET_OK;
}

ge::Operator *GluNPUOp::GetNPUOp() { return this->mul_; }

GluNPUOp::~GluNPUOp() {
  if (split_ != nullptr) {
    delete split_;
    split_ = nullptr;
  }
  if (mul_ != nullptr) {
    delete mul_;
    mul_ = nullptr;
  }
  if (act_ != nullptr) {
    delete act_;
    act_ = nullptr;
  }
}
}  // namespace mindspore::lite
