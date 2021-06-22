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

#include "src/delegate/tensorrt/op/tensorrt_shuffle.h"

namespace mindspore::lite {
int ShuffleTensorRTOp::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (network == nullptr) {
    MS_LOG(ERROR) << op_tag << "network is invalid";
    return RET_ERROR;
  }
  // auto activation_op;
  nvinfer1::IShuffleLayer *current_layer_ = network->addShuffle(*this->GetInnerInTensors()[0]);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << op_tag << "add Shuffle op failed for TensorRT.";
    return RET_ERROR;
  }
  switch (this->type()) {
    case schema::PrimitiveType_Unsqueeze:
      if (AddUnsqueezeOp(current_layer_) != RET_OK) {
        MS_LOG(ERROR) << op_tag << "AddUnSqueezeOp failed.";
        return RET_ERROR;
      }
      break;
    case schema::PrimitiveType_Squeeze:
      break;
    case schema::PrimitiveType_Transpose:
      break;
    default:
      MS_LOG(ERROR) << op_tag << "Unsupported op type.";
      return RET_ERROR;
  }
  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));
  return RET_OK;
}

int ShuffleTensorRTOp::AddSqueezeOp(nvinfer1::IShuffleLayer *current_layer_) {
  // TODO, upsqueeze only one input
  // squeeze
  auto squeeze_op = this->GetPrimitive()->value_as_Squeeze();
  if (squeeze_op == nullptr) {
    MS_LOG(ERROR) << op_tag << "AddSqueezeOp convert failed";
    return RET_ERROR;
  }
  if(in_tensors.size() > 1) {
    MS_LOG(WARNING) << op_tag << "AddSqueezeOp in_tensors.size needs check, size: " << in_tensors.size();
  }

  //axis
  auto axis = squeeze_op->axis();
  auto axis_val = std::vector<int64_t>(axis->begin(), axis->end());

  std::cout << op_tag << "liuxu axis->size(): " << axis_val.size() << std::endl;

  nvinfer1::Dims squeeze_dims;
  squeeze_dims.nbDims = in_tensors[0]->shape().size() - axis_val.size();
  std::cout << op_tag << "liuxu AddSqueezeOp, squeeze_dims.nbDims: " << squeeze_dims.nbDims << std::endl;

  for(unsigned i = 0; i < in_tensors[0]->shape().size(); i++) {
    for(int j = 0; j < squeeze_dims.nbDims;) {
      std::vector<int64_t>::iterator it = find(axis_val.begin(), axis_val.end(), i);
      if (it != axis_val.end()) {
        if (in_tensors[0]->shape()[i] != 1) {
          MS_LOG(WARNING) << op_tag << "AddSqueezeOp shape of axis needs check, axis: " << i << ", shape: " << in_tensors[0]->shape()[i];
        }
        continue;
      } else {
        squeeze_dims.d[j] = in_tensors[0]->shape()[i];
      }
      j++;
    }
  }

  for(auto d : squeeze_dims.d) {
    std::cout << op_tag << "squeeze_dims: "<< d << ", ";
  }

  std::cout << std::endl;
  current_layer_->setReshapeDimensions(squeeze_dims);
  return current_layer_->getOutput(0) == nullptr ? RET_ERROR: RET_OK;
}

int ShuffleTensorRTOp::AddUnsqueezeOp(nvinfer1::IShuffleLayer *current_layer_) {
  // TODO, upsqueeze only one input
  // Unsqueeze
  auto unsqueeze_op = this->GetPrimitive()->value_as_Unsqueeze();
  if (unsqueeze_op == nullptr) {
    MS_LOG(ERROR) << op_tag << "AddUnsqueezeOp convert failed";
    return RET_ERROR;
  }
  if (in_tensors.size() > 1) {
    MS_LOG(WARNING) << op_tag << "AddUnsqueezeOp in_tensors.size needs check, size: " << in_tensors.size();
  }
  // axis
  auto axis = unsqueeze_op->axis();
  std::cout << op_tag << "liuxu axis->size(): " << axis->size() << std::endl;

  nvinfer1::Dims unsqueeze_dims;
  unsqueeze_dims.nbDims = in_tensors[0]->shape().size() + axis->size();
  std::cout << op_tag << "liuxu AddUnsqueezeOp, unsqueeze_dims.nbDims: " << unsqueeze_dims.nbDims << std::endl;

  for (unsigned i = 0; i < axis->size(); i++) {
    unsqueeze_dims.d[axis->Get(i)] = 1;
  }

  for (unsigned i = 0; i < in_tensors[0]->shape().size(); i++) {
    for (int j = 0; j < unsqueeze_dims.nbDims;) {
      if (unsqueeze_dims.d[j] != 1) {
        unsqueeze_dims.d[j] = in_tensors[0]->shape()[i];
      }
      j++;
    }
  }

  for (auto d : unsqueeze_dims.d) {
    std::cout << op_tag << "unsqueeze_dims: " << d << ", ";
  }

  std::cout << std::endl;
  current_layer_->setReshapeDimensions(unsqueeze_dims);
  return current_layer_->getOutput(0) == nullptr ? RET_ERROR : RET_OK;
}
int ShuffleTensorRTOp::AddTransposeOp(nvinfer1::IShuffleLayer *current_layer_) { return RET_OK; }
}  // namespace mindspore::lite