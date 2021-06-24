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

#include "src/delegate/tensorrt/op/shuffle_tensorrt.h"

namespace mindspore::lite {
int ShuffleTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                               const std::vector<tensor::MSTensor *> &out_tensors) {
  if (in_tensors.size() < 1) {
    // squeeze & unsqueeze =1, transpose =2
    MS_LOG(ERROR) << "invaid input tensort size for shuffler: " << in_tensors.size();
    return RET_ERROR;
  }
  return RET_OK;
}

int ShuffleTensorRT::AddInnerOp(nvinfer1::INetworkDefinition *network) {
  if (network == nullptr) {
    MS_LOG(ERROR) << "network is invalid";
    return RET_ERROR;
  }
  nvinfer1::IShuffleLayer *current_layer = nullptr;
  switch (this->type()) {
    case schema::PrimitiveType_Unsqueeze: {
      current_layer = AddUnsqueezeOp(network);
      break;
    }
    case schema::PrimitiveType_Squeeze: {
      current_layer = AddSqueezeOp(network);
      break;
    }
    case schema::PrimitiveType_Transpose: {
      current_layer = AddTransposeOp(network);
      break;
    }
    case schema::PrimitiveType_Reshape: {
      current_layer = AddReshapeOp(network);
      break;
    }
    default:
      MS_LOG(ERROR) << "Unsupported op type.";
      return RET_ERROR;
  }
  if (current_layer == nullptr || current_layer->getOutput(0) == nullptr) {
    MS_LOG(ERROR) << "add layer failed for " << schema::EnumNamePrimitiveType(this->type());
    return RET_ERROR;
  }
  this->SetLayer(current_layer);
  this->AddInnerOutTensors(current_layer->getOutput(0));
  return RET_OK;
}

nvinfer1::IShuffleLayer *ShuffleTensorRT::AddSqueezeOp(nvinfer1::INetworkDefinition *network) {
  nvinfer1::IShuffleLayer *current_layer_ = network->addShuffle(*this->GetInnerInTensors()[0]);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "add Shuffle AddSqueezeOp failed for TensorRT.";
    return nullptr;
  }
  // squeeze
  auto squeeze_op = this->GetPrimitive()->value_as_Squeeze();
  if (squeeze_op == nullptr) {
    MS_LOG(ERROR) << "AddSqueezeOp convert failed";
    return nullptr;
  }

  // axis
  auto axis = squeeze_op->axis();
  if (axis == nullptr) {
    MS_LOG(ERROR) << "AddSqueezeOp has invalid axis";
    return nullptr;
  }
  auto axis_val = std::vector<int64_t>(axis->begin(), axis->end());

  if (in_tensors_.size() != 1) {
    MS_LOG(WARNING) << "AddSqueezeOp size of in tensort needs check: " << in_tensors_.size();
  }
  nvinfer1::Dims squeeze_dims;
  squeeze_dims.nbDims = in_tensors_[0]->shape().size() - axis_val.size();
  MS_LOG(INFO) << "AddSqueezeOp, squeeze_dims.nbDims: " << squeeze_dims.nbDims;

  for (unsigned i = 0; i < in_tensors_[0]->shape().size(); i++) {
    for (int j = 0; j < squeeze_dims.nbDims;) {
      std::vector<int64_t>::iterator it = find(axis_val.begin(), axis_val.end(), i);
      if (it != axis_val.end()) {
        if (in_tensors_[0]->shape()[i] != 1) {
          MS_LOG(WARNING) << "AddSqueezeOp shape of axis needs check, axis: " << i
                          << ", shape: " << in_tensors_[0]->shape()[i];
        }
        continue;
      } else {
        squeeze_dims.d[j] = in_tensors_[0]->shape()[i];
      }
      j++;
    }
  }

  current_layer_->setReshapeDimensions(squeeze_dims);
  return current_layer_;
}

nvinfer1::IShuffleLayer *ShuffleTensorRT::AddUnsqueezeOp(nvinfer1::INetworkDefinition *network) {
  nvinfer1::IShuffleLayer *current_layer_ = network->addShuffle(*this->GetInnerInTensors()[0]);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "add Shuffle AddUnsqueezeOp failed for TensorRT.";
    return nullptr;
  }
  // Unsqueeze
  auto unsqueeze_op = this->GetPrimitive()->value_as_Unsqueeze();
  if (unsqueeze_op == nullptr) {
    MS_LOG(ERROR) << "AddUnsqueezeOp convert failed";
    return nullptr;
  }
  if (in_tensors_.size() != 1) {
    MS_LOG(WARNING) << "AddUnsqueezeOp size of in tensort needs check: " << in_tensors_.size();
  }
  // axis
  auto axis = unsqueeze_op->axis();

  nvinfer1::Dims unsqueeze_dims;
  unsqueeze_dims.nbDims = in_tensors_[0]->shape().size() + axis->size();
  MS_LOG(INFO) << "AddSqueezeOp, unsqueeze_dims.nbDims: " << unsqueeze_dims.nbDims;

  for (unsigned i = 0; i < axis->size(); i++) {
    unsqueeze_dims.d[axis->Get(i)] = 1;
  }

  for (unsigned i = 0; i < in_tensors_[0]->shape().size(); i++) {
    for (int j = 0; j < unsqueeze_dims.nbDims;) {
      if (unsqueeze_dims.d[j] != 1) {
        unsqueeze_dims.d[j] = in_tensors_[0]->shape()[i];
      }
      j++;
    }
  }

  current_layer_->setReshapeDimensions(unsqueeze_dims);
  return current_layer_;
}

nvinfer1::IShuffleLayer *ShuffleTensorRT::AddTransposeOp(nvinfer1::INetworkDefinition *network) {
  nvinfer1::IShuffleLayer *current_layer_ = network->addShuffle(*this->GetInnerInTensors()[0]);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "add Shuffle AddUnsqueezeOp failed for TensorRT.";
    return nullptr;
  }
  auto transpose_op = this->GetPrimitive()->value_as_Transpose();
  if (transpose_op == nullptr) {
    MS_LOG(ERROR) << "AddTransposeOp convert failed";
    return nullptr;
  }
  if (in_tensors_.size() != 2) {
    MS_LOG(ERROR) << "AddTransposeOp size of in tensort needs check: " << in_tensors_.size();
    return nullptr;
  }
  // perm
  tensor::MSTensor *perm_ternsor = in_tensors_[1];
  if (perm_ternsor->data() == nullptr ||
      perm_ternsor->ElementsNum() != static_cast<int>(perm_ternsor->shape().size())) {
    MS_LOG(ERROR) << "AddTransposeOp perm_ternsor data is invalid.";
    return nullptr;
  }
  int *perm_data = reinterpret_cast<int *>(perm_ternsor->data());

  nvinfer1::Permutation *perm = new nvinfer1::Permutation();
  for (int i = 0; i < perm_ternsor->ElementsNum(); i++) {
    perm->order[i] = *perm_data;
    perm_data++;
  }
  // TODO, after shape use setSecondTranspose
  current_layer_->setFirstTranspose(*perm);
  return current_layer_;
}

nvinfer1::IShuffleLayer *ShuffleTensorRT::AddReshapeOp(nvinfer1::INetworkDefinition *network) {
  auto reshape_op = this->GetPrimitive()->value_as_Reshape();
  if (reshape_op == nullptr) {
    MS_LOG(ERROR) << "AddReshapeOp convert failed";
    return nullptr;
  }
  if (in_tensors_.size() != 2) {
    MS_LOG(ERROR) << "AddReshapeOp size of in tensort needs check: " << in_tensors_.size();
    return nullptr;
  }
  //input
  nvinfer1::IShuffleLayer *current_layer = nullptr;
  if (in_tensors_[0]->data() == nullptr) {
    current_layer = network->addShuffle(*this->GetInnerInTensors()[0]);
    if (current_layer == nullptr) {
      MS_LOG(ERROR) << "AddReshapeOp addShuffle failed.";
      return nullptr;
    }
    tensor::MSTensor *shape_tensor = in_tensors_[1];
    nvinfer1::Dims dims = GetCudaDimsByMsData(shape_tensor->data(), shape_tensor->ElementsNum());
    current_layer->setReshapeDimensions(dims);
  } else {
    MS_LOG(ERROR) << "AddReshapeOp unsupport infer shape mode.";
    return nullptr;
  }
  return current_layer;
}
}  // namespace mindspore::lite