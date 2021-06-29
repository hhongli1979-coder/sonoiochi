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
#ifndef MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_ELEMENTWISE_TENSORRT_H_
#define MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_ELEMENTWISE_TENSORRT_H_

#include "src/delegate/tensorrt/op/tensorrt_op.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_INVALID_OP_ATTR;
using mindspore::lite::RET_OK;
namespace mindspore::lite {
class ElementWiseTensorRT : public TensorRTOp {
 public:
  ElementWiseTensorRT(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                      const std::vector<tensor::MSTensor *> &out_tensors, const std::string &name)
      : TensorRTOp(primitive, in_tensors, out_tensors, name) {
    element_wise_ops_ = {
      {schema::PrimitiveType_AddFusion, nvinfer1::ElementWiseOperation::kSUM},
      {schema::PrimitiveType_PowFusion, nvinfer1::ElementWiseOperation::kPOW},
      {schema::PrimitiveType_DivFusion, nvinfer1::ElementWiseOperation::kDIV},
      {schema::PrimitiveType_SubFusion, nvinfer1::ElementWiseOperation::kSUB},
    };
  }

  ~ElementWiseTensorRT() override = default;

  int AddInnerOp(nvinfer1::INetworkDefinition *network) override;

  int IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                const std::vector<tensor::MSTensor *> &out_tensors) override;

 private:
  std::map<schema::PrimitiveType, nvinfer1::ElementWiseOperation> element_wise_ops_;
  nvinfer1::ElementWiseOperation element_wise_op_;
  nvinfer1::ITensor *ConvertScalarTensor(nvinfer1::INetworkDefinition *network);
  nvinfer1::ITensor *AddActivation(nvinfer1::INetworkDefinition *network, nvinfer1::ITensor *in_tensor);
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_ELEMENTWISE_TENSORRT_H_