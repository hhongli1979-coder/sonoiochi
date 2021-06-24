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
#ifndef MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_SOFTMAX_TENSORRT_H_
#define MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_SOFTMAX_TENSORRT_H_

#include "src/delegate/tensorrt/op/tensorrt_op.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
namespace mindspore::lite {

class SoftMaxTensorRT : public TensorRTOp {
 public:
  SoftMaxTensorRT(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                  const std::vector<tensor::MSTensor *> &out_tensors, std::string name)
      : TensorRTOp(primitive, in_tensors, out_tensors, name) {}

  ~SoftMaxTensorRT() override {}

  int Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
           const std::vector<tensor::MSTensor *> &out_tensors);

  int AddInnerOp(nvinfer1::INetworkDefinition *network) override;

  int IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                const std::vector<tensor::MSTensor *> &out_tensors) override;

  static nvinfer1::ISoftMaxLayer *AddSoftMaxOp(nvinfer1::INetworkDefinition *network, TensorRTOp *tensorrt_op);

 protected:
  nvinfer1::ILayer *layer_ = nullptr;
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_SOFTMAX_TENSORRT_H_