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
  if (element_wise_ops_.find(this->type()) == element_wise_ops_.end()) {
    MS_LOG(ERROR) << "invaid PrimitiveType for ElementWiseTensorRT, PrimitiveType: " << this->type();
    return RET_ERROR;
  }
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
  nvinfer1::ITensor *op_out_tensor = nullptr;
  switch (this->type()) {
    case schema::PrimitiveType_AddFusion:
    case schema::PrimitiveType_DivFusion:
    case schema::PrimitiveType_SubFusion: {
      op_out_tensor = AddActivationTypeOp(network);
      break;
    }
    case schema::PrimitiveType_PowFusion: {
      op_out_tensor = AddPowOp(network);
      break;
    }
    default:
      MS_LOG(ERROR) << "unknown primitive type";
      return RET_ERROR;
  }
  if (op_out_tensor == nullptr) {
    MS_LOG(ERROR) << "create out tensor failed for: " << this->op_name_;
    return RET_ERROR;
  }
  op_out_tensor->setName(out_tensors_[0]->tensor_name().c_str());
  this->AddInnerOutTensors(op_out_tensor);
  return RET_OK;
}

nvinfer1::ITensor *ElementWiseTensorRT::AddActivationTypeOp(nvinfer1::INetworkDefinition *network) {
  if (this->GetInnerInTensors().size() != 2) {
    MS_LOG(ERROR) << "invaild in tensor size of sum op";
    return nullptr;
  }

  nvinfer1::ElementWiseOperation trt_op;
  schema::ActivationType activation = schema::ActivationType::ActivationType_NO_ACTIVATION;
  switch (this->type()) {
    case schema::PrimitiveType_AddFusion: {
      auto ms_op = this->op_primitive_->value_as_AddFusion();
      if (ms_op == nullptr) {
        MS_LOG(ERROR) << "convert AddFusion failed";
        return nullptr;
      }
      trt_op = nvinfer1::ElementWiseOperation::kSUM;
      activation = ms_op->activation_type();
      break;
    }
    case schema::PrimitiveType_DivFusion: {
      auto ms_op = this->op_primitive_->value_as_DivFusion();
      if (ms_op == nullptr) {
        MS_LOG(ERROR) << "convert AddFusion failed";
        return nullptr;
      }
      trt_op = nvinfer1::ElementWiseOperation::kDIV;
      activation = ms_op->activation_type();
      break;
    }
    case schema::PrimitiveType_SubFusion: {
      auto ms_op = this->op_primitive_->value_as_SubFusion();
      if (ms_op == nullptr) {
        MS_LOG(ERROR) << "convert AddFusion failed";
        return nullptr;
      }
      trt_op = nvinfer1::ElementWiseOperation::kSUB;
      activation = ms_op->activation_type();
      break;
    }
    default:
      MS_LOG(ERROR) << "unknown primitive type";
      return nullptr;
  }

  nvinfer1::IElementWiseLayer *cal_layer =
    network->addElementWise(*this->GetInnerInTensors()[0], *this->GetInnerInTensors()[1], trt_op);

  if (cal_layer == nullptr) {
    MS_LOG(ERROR) << "addElementWise failed for TensorRT.";
    return nullptr;
  }
  cal_layer->setName(op_name_.c_str());
  this->SetLayer(cal_layer);
  nvinfer1::ITensor *op_out_tensor = cal_layer->getOutput(0);

  // TODO acitvation
  if (activation != schema::ActivationType::ActivationType_NO_ACTIVATION) {
    // ....
    // op_out_tensor = ;
    MS_LOG(WARNING) << "TODO: AddFusion has activation, need complite.";
  }
  return op_out_tensor;
}

nvinfer1::ITensor *ElementWiseTensorRT::AddPowOp(nvinfer1::INetworkDefinition *network) {
  auto pow_op = this->op_primitive_->value_as_PowFusion();
  if (pow_op == nullptr) {
    MS_LOG(ERROR) << "convert PowFusion failed";
    return nullptr;
  }
  if (this->inputs().size() != 2) {
    MS_LOG(ERROR) << "invaild in tensor size of sum op";
    return nullptr;
  }
  // convert constant input into same dims
  nvinfer1::IElementWiseLayer *cal_layer = nullptr;
  nvinfer1::ITensor *constant_tensor = nullptr;
  if (this->in_tensors_.size() == 2 && this->in_tensors_[0]->data() == nullptr &&
      this->in_tensors_[1]->data() != nullptr) {
    if (this->in_tensors_[1]->data_type() == TypeId::kNumberTypeFloat32) {
      float *pow_data_ptr = static_cast<float *>(this->in_tensors_[1]->data());
      float pow_value = *pow_data_ptr;
      MS_LOG(INFO) << "float pow value: " << pow_value;
      constant_tensor = lite::CreateConstantTensorFromScalar(network, this->in_tensors_[0]->shape(), pow_value);
    } else if (this->in_tensors_[1]->data_type() == TypeId::kNumberTypeInt) {
      int *pow_data_ptr = static_cast<int *>(this->in_tensors_[1]->data());
      int pow_value = *pow_data_ptr;
      MS_LOG(INFO) << "int pow value: " << pow_value;
      constant_tensor = lite::CreateConstantTensorFromScalar(network, this->in_tensors_[0]->shape(), pow_value);
    } else {
      MS_LOG(WARNING) << "TODO other data type";
    }
    if (constant_tensor == nullptr) {
      MS_LOG(ERROR) << "constant_tensor create failed";
      return nullptr;
    }
    cal_layer =
      network->addElementWise(*this->GetInnerInTensors()[0], *constant_tensor, nvinfer1::ElementWiseOperation::kPOW);
  }

  if (cal_layer == nullptr) {
    MS_LOG(ERROR) << "addElementWise failed for TensorRT.";
    return nullptr;
  }
  cal_layer->setName(op_name_.c_str());
  MS_LOG(INFO) << "pow layer name: " << op_name_.c_str();
  this->SetLayer(cal_layer);

  // TODO scale and shift
  float scale = pow_op->scale();
  float shift = pow_op->shift();
  if (abs(scale - 1) >= 1.0e-05 || abs(shift - 0) >= 1.0e-05) {
    MS_LOG(WARNING) << "TODO deal with scale and shift for pow";
  }

  nvinfer1::ITensor *op_out_tensor = cal_layer->getOutput(0);

  return op_out_tensor;
}
}  // namespace mindspore::lite
