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

#include "src/delegate/tensorrt/op/tensorrt_concate.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"

namespace mindspore::lite {

int ConcateTensorRTOp::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_Concat) {
    MS_LOG(ERROR) << op_tag << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << op_tag << "network is invalid";
    return RET_ERROR;
  }

  // Concat
  auto concate_op = this->GetPrimitive()->value_as_Concat();  // ActionT structure
  if (concate_op == nullptr) {
    MS_LOG(ERROR) << op_tag << "concate_op convert failed";
    return RET_ERROR;
  }

  int axis = RET_INVALID_OP_ATTR;
  axis = concate_op->axis();
  nvinfer1::IConcatenationLayer *current_layer_ = nullptr;

  // input tensor list
  std::vector<nvinfer1::ITensor *> input_tensors_vector;
  int i = 0;
  for (auto one_tensor : in_tensors) {
    std::cout << op_tag << "liuxu one_tensor->shape()[0]: " << one_tensor->shape()[0]
              << ", shape().size: " << one_tensor->shape().size() << ", tensor name: " << one_tensor->tensor_name()
              << std::endl;

    if (one_tensor->data() != nullptr) {
      input_tensors_vector.push_back(lite::CreateConstantTensorFromMS(network, one_tensor));
      i++;
    } else {
      // TODO , is output tensort from last op, need more accuate way
      // mindspore/lite/src/tensor.h
      std::cout << op_tag << "liuxu this tensor is not constant, tensor name: " << one_tensor->tensor_name()
                << std::endl;
    }
  }

  nvinfer1::ITensor *input_tensors[i];
  std::copy(input_tensors_vector.begin(), input_tensors_vector.end(), input_tensors);

  std::cout << op_tag << "liuxu inputTensort i: " << i << std::endl;
  current_layer_ = network->addConcatenation(input_tensors, i);
  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << op_tag << "add activation op failed for TensorRT.";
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