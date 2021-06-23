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

#include "src/delegate/tensorrt/op/activation_tensorrt.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "src/delegate/delegate_utils.h"

namespace mindspore::lite {
int ActivationTensorRT::Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
          const std::vector<tensor::MSTensor *> &out_tensors) {
  // TODO
  return RET_OK;
}
int ActivationTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
              const std::vector<tensor::MSTensor *> &out_tensors) {
  auto activation_op = primitive->value_as_Activation();
  if (activation_op == nullptr) {
    MS_LOG(ERROR) << "convert failed";
    return RET_ERROR;
  }
  if (in_tensors.size() != 1 || out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid tensor size of activation";
    return RET_ERROR;
  }
  return RET_OK;
}
int ActivationTensorRT::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Activation) {
    MS_LOG(ERROR) << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << "network is invalid";
    return RET_ERROR;
  }
  // Activation
  auto activation_op = this->GetPrimitive()->value_as_Activation();  // ActionT structure
  if (activation_op == nullptr) {
    MS_LOG(ERROR) << "op action convert failed";
    return RET_ERROR;
  }
  nvinfer1::IActivationLayer *current_layer_ = nullptr;

  nvinfer1::ActivationType action_code = ActivationTypeConverter(activation_op->activation_type());

  current_layer_ = network->addActivation(*this->GetInnerInTensors()[0], action_code);
  // TODO current_layer_->setBeta
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "add activation op failed for TensorRT.";
    return RET_ERROR;
  }

  if (activation_op->alpha() != current_layer_->getAlpha()) {
    current_layer_->setAlpha(activation_op->alpha());
  }

  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));

  return RET_OK;
}
}  // namespace mindspore::lite