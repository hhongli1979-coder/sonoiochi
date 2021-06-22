/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "src/delegate/tensorrt/op/tensorrt_gather.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"

namespace mindspore::lite {
int GatherTensorRTOp::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                                const std::vector<tensor::MSTensor *> &out_tensors) {
  // TODO no need of input parm
  if (in_tensors[1]->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << op_tag << "Gather indices only support Int32";
    return RET_ERROR;
  }
  if (in_tensors.size() >= 3 && in_tensors[2]->ElementsNum() == 1) {
    axis_ = static_cast<int *>(in_tensors[2]->data())[0];
  } else {
    MS_LOG(ERROR) << op_tag << "TensorRT axis is attribute.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GatherTensorRTOp::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Gather) {
    MS_LOG(ERROR) << op_tag << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << op_tag << "network is invalid";
    return RET_ERROR;
  }

  // Gather
  // auto activation_op = this->GetPrimitive()->value_as_Gather(); //ActionT structure
  // if (activation_op == nullptr) {
  //   MS_LOG(ERROR) << op_tag << "op action convert failed";
  //   return RET_ERROR;
  // }

  nvinfer1::IGatherLayer *current_layer_ = nullptr;
  // TODO shape layer has many input?
  std::cout << op_tag << "liuxu this->GetInnerInTensors().size(): " << this->GetInnerInTensors().size() << std::endl;
  // TODO change MSTensor to ITensor
  nvinfer1::ITensor *add_tensor = lite::CreateConstantTensorFromMS(network, this->in_tensors[1]);
  if (add_tensor == nullptr) {
    MS_LOG(ERROR) << op_tag << "add a new tensor failed for TensorRT GatherTensorRTOp.";
    return RET_ERROR;
  }
  // TODO add_tensor should be constant
  current_layer_ = network->addGather(*this->GetInnerInTensors()[0], *add_tensor /*indices*/, axis_ /*axis*/);
  if (current_layer_ == nullptr) {
    MS_LOG(DEBUG) << op_tag << "add shape op failed for TensorRT.";
    return RET_ERROR;
  }
  std::cout << op_tag << "liuxu out_tensors.size() : " << out_tensors.size() << std::endl;
  std::cout << op_tag << "liuxu current_layer_->getNbOutputs() : " << current_layer_->getNbOutputs() << std::endl;
  if (out_tensors.size() != (size_t)current_layer_->getNbOutputs()) {
    MS_LOG(WARNING) << op_tag << "output ITensor and MSTensor has different size, need check.";
    return RET_ERROR;
  }
  for (size_t i = 0; i < out_tensors.size(); i++) {
    current_layer_->getOutput(i)->setName(out_tensors[i]->tensor_name().c_str());
  }

  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));

  return RET_OK;
}
};  // namespace mindspore::lite