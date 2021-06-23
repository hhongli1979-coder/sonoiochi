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

#include "src/delegate/tensorrt/op/elementwise_tensorrt.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"

namespace mindspore::lite {
int ElementWiseTensorRT::Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
  const std::vector<tensor::MSTensor *> &out_tensors) {
  element_wise_ops_.clear();
  element_wise_ops_ = {
    {schema::PrimitiveType_AddFusion, nvinfer1::ElementWiseOperation::kSUM},
    {schema::PrimitiveType_PowFusion, nvinfer1::ElementWiseOperation::kPOW},
    {schema::PrimitiveType_DivFusion, nvinfer1::ElementWiseOperation::kDIV},
    {schema::PrimitiveType_SubFusion, nvinfer1::ElementWiseOperation::kSUB},
  };
  return RET_OK;
}
int ElementWiseTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
  const std::vector<tensor::MSTensor *> &out_tensors) {
  if (element_wise_ops_.size() == 0) {
    int ret = Init(primitive, in_tensors, out_tensors);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "init failed";
      return RET_ERROR;
    }
  }
  if (element_wise_ops_.find(this->type()) == element_wise_ops_.end()) {
    MS_LOG(ERROR) << "invaid PrimitiveType for ElementWiseTensorRT, PrimitiveType: " << this->type();
    return RET_ERROR;
  }
  if (in_tensors.size() < 2) {
    MS_LOG(ERROR) << "invaid input tensort size: " << in_tensors.size();
    return RET_ERROR;
  }
  return RET_OK;
}
int ElementWiseTensorRT::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (network == nullptr || this->GetInnerInTensors().size() < 2) {
    MS_LOG(ERROR) << "network or input tensor size is invalid";
    return RET_ERROR;
  }
  nvinfer1::ElementWiseOperation trt_op;
  if (element_wise_ops_.find(this->type()) == element_wise_ops_.end()) {
    MS_LOG(ERROR) << "invaid PrimitiveType for ElementWiseTensorRT, PrimitiveType: " << this->type();
    return RET_ERROR;
  } else {
    trt_op = element_wise_ops_[this->type()];
  }
  nvinfer1::IElementWiseLayer *current_layer_ = network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], trt_op);

  if (current_layer_ == nullptr) {
    MS_LOG(ERROR) << "addElementWise failed for TensorRT.";
    return RET_ERROR;
  }
  this->SetLayer(current_layer_);
  this->AddInnerOutTensors(current_layer_->getOutput(0));
  return RET_OK;
}
}
