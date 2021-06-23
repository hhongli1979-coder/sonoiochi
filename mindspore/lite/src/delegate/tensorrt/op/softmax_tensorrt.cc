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

#include "src/delegate/tensorrt/op/softmax_tensorrt.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "NvInfer.h"

namespace mindspore::lite {
int SoftMaxTensorRT::Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                          const std::vector<tensor::MSTensor *> &out_tensors) {
  // TODO
  return RET_OK;
}

int SoftMaxTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                               const std::vector<tensor::MSTensor *> &out_tensors) {
  auto softmax_op = primitive->value_as_Softmax();
  if (softmax_op == nullptr) {
    MS_LOG(ERROR) << "convert failed";
    return RET_ERROR;
  }
  if (in_tensors.size() != 1 || out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid tensor size of softmax";
    return RET_ERROR;
  }
  return RET_OK;
}

int SoftMaxTensorRT::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (network == nullptr) {
    MS_LOG(ERROR) << "network is invalid";
    return RET_ERROR;
  }
  nvinfer1::ISoftMaxLayer *current_layer_ = AddSoftMaxOp(network, this);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "add softmax op failed for TensorRT.";
    return RET_ERROR;
  }
  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));
  return RET_OK;
}

nvinfer1::ISoftMaxLayer *SoftMaxTensorRT::AddSoftMaxOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network,
                                                       TensorRTOp *tensorrt_op) {
  nvinfer1::ISoftMaxLayer *current_layer_ = network->addSoftMax(*tensorrt_op->GetInnerInTensors()[0]);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "add softmax op failed for TensorRT.";
    return nullptr;
  }
  auto softmax_op = tensorrt_op->GetPrimitive()->value_as_Softmax();
  if (softmax_op == nullptr) {
    MS_LOG(ERROR) << "convert failed";
    return nullptr;
  }

  auto axis = softmax_op->axis();
  if (axis == nullptr) {
    MS_LOG(ERROR) << "has invalid axis";
    return nullptr;
  }
  auto axis_val = std::vector<int64_t>(axis->begin(), axis->end());

  if (axis_val.size() != 1) {
    MS_LOG(WARNING) << "axis needs check";
  }

  if (axis_val[0] >= tensorrt_op->GetInnerInTensors()[0]->getDimensions().nbDims) {
    MS_LOG(ERROR) << "axis is larger than input tensor dims.";
    return nullptr;
  }
  current_layer_->setAxes(axis_val[0]);
  return current_layer_;
}
}  // namespace mindspore::lite