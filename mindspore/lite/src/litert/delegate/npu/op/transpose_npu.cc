/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "src/litert/delegate/npu/op/transpose_npu.h"
namespace mindspore::lite {
int TransposeNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                              const std::vector<mindspore::MSTensor> &out_tensors) {
  if (in_tensors.size() <= 1) {
    MS_LOG(ERROR) << "Npu transpose must get fixed values of transpose axis.";
    return RET_ERROR;
  }
  auto perm_num = in_tensors.at(1).ElementNum();
  if (in_tensors.at(1).Data() == nullptr) {
    MS_LOG(ERROR) << "Npu transpose must get fixed values of transpose axis.";
    return RET_ERROR;
  }
  auto perm_data = reinterpret_cast<const int *>(in_tensors.at(1).Data().get());
  for (int i = 0; i < perm_num; i++) {
    perm_.push_back(perm_data[i]);
  }
  return RET_OK;
}

int TransposeNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                         const std::vector<mindspore::MSTensor> &out_tensors) {
  permute_ = new (std::nothrow) hiai::op::Permute(name_);
  if (permute_ == nullptr) {
    MS_LOG(ERROR) << "New permute npu operator for node: " << name_ << " failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TransposeNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                                 const std::vector<mindspore::MSTensor> &out_tensors,
                                 const std::vector<ge::Operator *> &npu_inputs) {
  permute_->set_input_x(*npu_inputs[0]);
  permute_->set_attr_order(perm_);
  return RET_OK;
}

ge::Operator *TransposeNPUOp::GetNPUOp() { return this->permute_; }

TransposeNPUOp::~TransposeNPUOp() {
  if (permute_ == nullptr) {
    delete permute_;
    permute_ = nullptr;
  }
}
}  // namespace mindspore::lite
