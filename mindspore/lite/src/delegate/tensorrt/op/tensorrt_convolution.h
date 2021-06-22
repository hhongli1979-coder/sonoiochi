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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_CONVOLUTION_
#define MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_CONVOLUTION_

#include "src/delegate/tensorrt/op/tensorrt_op.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_INVALID_OP_ATTR;
using mindspore::lite::RET_OK;
namespace mindspore::lite {

class ConvolutionTensorRTOp : public TensorRTOp {
 public:
  ConvolutionTensorRTOp(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                        const std::vector<tensor::MSTensor *> &out_tensors, std::string name)
      : TensorRTOp(primitive, in_tensors, out_tensors, name) {}

  ~ConvolutionTensorRTOp() override {}

  int Init(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
           const std::vector<tensor::MSTensor *> &out_tensors) {
    // TODO
    return RET_OK;
  }

  int AddInnerOp(TensorrtUniquePtr<nvinfer1::INetworkDefinition> &network) override;

  int IsSupport(const schema::Primitive *primitive, const std::vector<tensor::MSTensor *> &in_tensors,
                const std::vector<tensor::MSTensor *> &out_tensors) override {
    // TODO
    return RET_OK;
  }

 private:
  const char *op_tag = "ConvolutionTensorRTOp: ";

  void SetAttributes(const schema::Conv2DFusion *ms_op, nvinfer1::IConvolutionLayer *current_layer_);

  inline nvinfer1::Dims *DimsConverter(std::vector<int64_t> vetcor) {
    nvinfer1::Dims *dims = new (std::nothrow) nvinfer1::Dims();
    if (dims == nullptr) {
      MS_LOG(ERROR) << op_tag << "DimsConverter create Dims failed";
      return nullptr;
    }
    if (!vetcor.empty() && vetcor.size() >= 1) {
      dims->nbDims = vetcor.size();
      for (int i = 0; i < dims->nbDims; i++) {
        dims->d[i] = vetcor[i];
      }
    }
    return dims;
  }
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_OP_CONVOLUTION_