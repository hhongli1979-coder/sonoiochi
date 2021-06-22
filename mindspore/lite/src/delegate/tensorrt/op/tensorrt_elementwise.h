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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_ELEMENTWISE_
#define MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_ELEMENTWISE_

#include "src/delegate/tensorrt/op/tensorrt_op.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::RET_INVALID_OP_ATTR;
namespace mindspore::lite{

class ElementWiseTensorRTOp : public TensorRTOp {
  public:
  ElementWiseTensorRTOp(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
    const std::vector<tensor::MSTensor *> &out_tensors, std::string name)
  : TensorRTOp(primitive, in_tensors, out_tensors, name) {}

  ~ElementWiseTensorRTOp() override {
  }

  int Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
    const std::vector<tensor::MSTensor *> &out_tensors) {
    // TODO
    return RET_OK;
  }

  int AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) override;

  int IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
    const std::vector<tensor::MSTensor *> &out_tensors) override{
    // TODO
    return RET_OK;
  }
  private:
  const char* op_tag = "ElementWiseTensorRTOp: ";
  nvinfer1::IElementWiseLayer *AddSumOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
      return network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], nvinfer1::ElementWiseOperation::kSUM);
  }
  nvinfer1::IElementWiseLayer *AddPowOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
      return network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], nvinfer1::ElementWiseOperation::kPOW);
  }
  nvinfer1::IElementWiseLayer *AddDivOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
      return network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], nvinfer1::ElementWiseOperation::kDIV);
  }
  nvinfer1::IElementWiseLayer *AddSubOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
      return network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], nvinfer1::ElementWiseOperation::kSUB);
  }
};
}
#endif // MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_ELEMENTWISE_