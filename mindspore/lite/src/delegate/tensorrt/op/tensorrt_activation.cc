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

#include "src/delegate/tensorrt/op/tensorrt_activation.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "src/delegate/delegate_utils.h"

namespace mindspore::lite {

int ActivationTensorRTOp::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Activation) {
    MS_LOG(ERROR) << op_tag << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << op_tag << "network is invalid";
    return RET_ERROR;
  }
  // Activation
  auto activation_op = this->GetPrimitive()->value_as_Activation();  // ActionT structure
  if (activation_op == nullptr) {
    MS_LOG(ERROR) << op_tag << "op action convert failed";
    return RET_ERROR;
  }
  nvinfer1::IActivationLayer *current_layer_ = nullptr;
  std::cout << op_tag << "liuxu activation_op->activation_type(): " << activation_op->activation_type() << std::endl;

  nvinfer1::ActivationType action_code = ActivationTypeConverter(activation_op->activation_type());

  current_layer_ = network->addActivation(*this->GetInnerInTensors()[0], action_code);
  // TODO current_layer_->setBeta
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << op_tag << "add activation op failed for TensorRT.";
    return RET_ERROR;
  }

  std::cout << op_tag << "liuxu activation_op->alpha(): " << activation_op->alpha() << ", current_layer_->getAlpha()"
            << current_layer_->getAlpha() << std::endl;
  if (activation_op->alpha() != current_layer_->getAlpha()) {
    current_layer_->setAlpha(activation_op->alpha());
  }

  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));

  return RET_OK;
}
}  // namespace mindspore::lite