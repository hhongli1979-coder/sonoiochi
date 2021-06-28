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
int ElementWiseTensorRT::IsSupport(const schema::Primitive *primitive,
                                   const std::vector<tensor::MSTensor *> &in_tensors,
                                   const std::vector<tensor::MSTensor *> &out_tensors) {
  auto iter = element_wise_ops_.find(this->type());
  if (iter == element_wise_ops_.end()) {
    MS_LOG(ERROR) << "invaid PrimitiveType for ElementWiseTensorRT, PrimitiveType: " << this->type();
    return RET_ERROR;
  }
  element_wise_op_ = iter->second;
  if (in_tensors.size() != 2 || out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invaid tensort size";
    return RET_ERROR;
  }
  return RET_OK;
}
int ElementWiseTensorRT::AddInnerOp(nvinfer1::INetworkDefinition *network) {
  if (network == nullptr || this->inputs().size() != 2) {
    MS_LOG(ERROR) << "network or input tensor size is invalid";
    return RET_ERROR;
  }
  // create ITensor from MSTensor scalar
  if ((element_wise_op_ == nvinfer1::ElementWiseOperation::kPOW ||
       element_wise_op_ == nvinfer1::ElementWiseOperation::kDIV) &&
      this->inputs()[1]->shape().size() == 0) {
    nvinfer1::ITensor *scalar_input = ConvertScalarTensor(network);
    if (scalar_input == nullptr) {
      MS_LOG(ERROR) << "create Itensor from scalar failed";
      return RET_ERROR;
    }
    this->AddInnerInTensors(scalar_input);
  }
  // add elementwise
  if (this->tensorrt_in_tensors_.size() != 2) {
    MS_LOG(ERROR) << "invalid inner in tensors cnt: " << this->tensorrt_in_tensors_.size();
    return RET_ERROR;
  }
  nvinfer1::IElementWiseLayer *cal_layer =
    network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], element_wise_op_);

  if (cal_layer == nullptr) {
    MS_LOG(ERROR) << "addElementWise failed for TensorRT.";
    return RET_ERROR;
  }
  cal_layer->setName(op_name_.c_str());
  this->SetLayer(cal_layer);
  nvinfer1::ITensor *op_out_tensor = cal_layer->getOutput(0);
  if (op_out_tensor == nullptr) {
    MS_LOG(ERROR) << "addElementWise out tensor is nullptr.";
    return RET_ERROR;
  }
  // add activation
  nvinfer1::ITensor *activation_out_tensor = AddActivation(network, op_out_tensor);
  op_out_tensor = (activation_out_tensor == nullptr) ? op_out_tensor : activation_out_tensor;

  // TODO scale and shift
  // float scale = pow_op->scale();
  // float shift = pow_op->shift();
  // if (abs(scale - 1) >= 1.0e-05 || abs(shift - 0) >= 1.0e-05) {
  //   MS_LOG(WARNING) << "TODO deal with scale and shift for pow";
  // }

  op_out_tensor->setName(out_tensors_[0]->tensor_name().c_str());
  this->AddInnerOutTensors(op_out_tensor);
  return RET_OK;
}
nvinfer1::ITensor *ElementWiseTensorRT::ConvertScalarTensor(nvinfer1::INetworkDefinition *network) {
  nvinfer1::ITensor *scalar_input = nullptr;
  if (this->in_tensors_[1]->data_type() == TypeId::kNumberTypeFloat32) {
    float *data_ptr = static_cast<float *>(this->in_tensors_[1]->data());
    float value = *data_ptr;
    MS_LOG(INFO) << "float scalar value: " << value;
    scalar_input = lite::CreateBroadcastTensorFromScalar(network, this->in_tensors_[0]->shape(), value);
  } else if (this->in_tensors_[1]->data_type() == TypeId::kNumberTypeInt32) {
    int *data_ptr = static_cast<int *>(this->in_tensors_[1]->data());
    int value = *data_ptr;
    MS_LOG(INFO) << "int scalar value: " << value;
    scalar_input = lite::CreateBroadcastTensorFromScalar(network, this->in_tensors_[0]->shape(), value);
  }
  return scalar_input;
}
nvinfer1::ITensor *ElementWiseTensorRT::AddActivation(nvinfer1::INetworkDefinition *network,
                                                      nvinfer1::ITensor *in_tensor) {
  schema::ActivationType activation = schema::ActivationType::ActivationType_NO_ACTIVATION;
  switch (element_wise_op_) {
    case nvinfer1::ElementWiseOperation::kSUM: {
      auto sum_op = op_primitive_->value_as_AddFusion();
      if (sum_op == nullptr) {
        MS_LOG(ERROR) << "AddFusion convert failed.";
        return nullptr;
      }
      activation = sum_op->activation_type();
      break;
    }
    case nvinfer1::ElementWiseOperation::kDIV: {
      auto div_op = op_primitive_->value_as_DivFusion();
      if (div_op == nullptr) {
        MS_LOG(ERROR) << "DivFusion convert failed.";
        return nullptr;
      }
      activation = div_op->activation_type();
      break;
    }
    case nvinfer1::ElementWiseOperation::kSUB: {
      auto sub_op = op_primitive_->value_as_SubFusion();
      if (sub_op == nullptr) {
        MS_LOG(ERROR) << "SubFusion convert failed.";
        return nullptr;
      }
      activation = sub_op->activation_type();
      break;
    }
    default:
      MS_LOG(INFO) << "no activation need for: " << op_name_;
  }
  nvinfer1::ITensor *activation_out_tensor = nullptr;
  if (activation != schema::ActivationType::ActivationType_NO_ACTIVATION) {
    MS_LOG(WARNING) << "TODO need add activation";
  }
  return activation_out_tensor;
}
}  // namespace mindspore::lite
