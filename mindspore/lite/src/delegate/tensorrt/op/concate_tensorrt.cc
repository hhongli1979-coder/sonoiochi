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

#include "src/delegate/tensorrt/op/concate_tensorrt.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"

namespace mindspore::lite {
int ConcateTensorRT::Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
          const std::vector<tensor::MSTensor *> &out_tensors) {
  // TODO
  return RET_OK;
}
int ConcateTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
              const std::vector<tensor::MSTensor *> &out_tensors) {
  auto concate_op = primitive->value_as_Concat();
  if (concate_op == nullptr) {
    MS_LOG(ERROR) << "convert failed";
    return RET_ERROR;
  }
  if (in_tensors.size() < 1 || out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid tensor size of concate";
    return RET_ERROR;
  }
  return RET_OK;
}
int ConcateTensorRT::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Concat) {
    MS_LOG(ERROR) << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << "network is invalid";
    return RET_ERROR;
  }

  // Concat
  auto concate_op = this->GetPrimitive()->value_as_Concat();  // ActionT structure
  if (concate_op == nullptr) {
    MS_LOG(ERROR) << "concate_op convert failed";
    return RET_ERROR;
  }
  MS_LOG(INFO) << "in tensort size of concate: " << tensorrt_in_tensors_.size();
  if (tensorrt_in_tensors_.size() != in_tensors.size()) {
    MS_LOG(ERROR) << "concate_op in tensor is invalid";
    return RET_ERROR;
  }

  int axis = RET_INVALID_OP_ATTR;
  axis = concate_op->axis();
  nvinfer1::IConcatenationLayer *current_layer_ = nullptr;

  nvinfer1::ITensor *trt_input_tensors[tensorrt_in_tensors_.size()];
  std::copy(tensorrt_in_tensors_.begin(), tensorrt_in_tensors_.end(), trt_input_tensors);

  current_layer_ = network->addConcatenation(trt_input_tensors, static_cast<int>(tensorrt_in_tensors_.size()));
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "addConcatenation failed for TensorRT.";
    return RET_ERROR;
  }

  if (axis != RET_INVALID_OP_ATTR) {
    current_layer_->setAxis(axis);
  }

  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));

  return RET_OK;
}

}  // namespace mindspore::lite