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

#include "src/delegate/tensorrt/op/tensorrt_constant.h"

namespace mindspore::lite {

int ConstantTensorRTOp::AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) {
  if (this->type() != schema::PrimitiveType_ConstantOfShape) {
    MS_LOG(ERROR) << op_tag << "wrong schema type";
    return RET_ERROR;
  }
  if (network == nullptr) {
    MS_LOG(ERROR) << op_tag << "network is invalid";
    return RET_ERROR;
  }
  // ConstantOfShape
  auto activation_op = this->GetPrimitive()->value_as_ConstantOfShape();
  if (activation_op == nullptr) {
    MS_LOG(ERROR) << op_tag << "op convert failed";
    return RET_ERROR;
  }

  // auto prim_val = activation_op->value();
  // if (prim_val == nullptr) {
  //   MS_LOG(ERROR) << op_tag << "val is nullptr";
  //   return RET_ERROR;
  // }
  // auto val = std::vector<float>(prim_val->begin(), prim_val->end());
  // if (val.empty() || val.size() > 1) {
  //   MS_LOG(ERROR) << op_tag << "val is invalid";
  //   return RET_ERROR;
  // }

  // nvinfer1::DataType data_type = DataTypeConverter(activation_op->data_type());

  // // input tensor is dims
  // if (tensorrt_in_tensors_.empty() || tensorrt_in_tensors_.size() > 1) {
  //   MS_LOG(ERROR) << op_tag << "tensorrt_in_tensors_ is invalid";
  //   return RET_ERROR;
  // }
  // nvinfer1::Dims *dims = new nvinfer1::Dims();
  // dims->nbDims = tensorrt_in_tensors_[0].size();
  // unsigned long element_num = 1;
  // for (size_t i = 0; i < tensorrt_in_tensors_[0].size(); i++) {
  //   if (dims->d[i] <= 0) {
  //     MS_LOG(ERROR) << op_tag << "invalid dim of tensorrt_in_tensors_";
  //     return RET_ERROR;
  //   }
  //   dims->d[i] = tensorrt_in_tensors_[0][i];
  //   element_num *= dims->d[i];
  //   std::cout << op_tag << " dims->d[i]: " << i << " value: " << dims->d[i];
  // }
  // std::cout << std::endl;

  // // weight
  // nvinfer1::Weights weights{data_type, (void*) (&val[0]), element_num};

  // nvinfer1::IConstantLayer *current_layer_ = network->addConstant(*dims, weights);

  // if (current_layer_ == nullptr) {
  //   MS_LOG(ERROR) << op_tag << "add op failed for TensorRT.";
  //   return RET_ERROR;
  // }

  // this->SetLayer(current_layer_);

  return RET_OK;
}

}  // namespace mindspore::lite