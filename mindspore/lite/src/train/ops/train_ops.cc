/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "src/train/ops/train_ops.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/ir/tensor.h"

namespace mindspore::lite {

int BiasGrad::InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) {
  if (1 != inputs.size()) {
    MS_LOG(ERROR) << "BiasGrad should have one input";
    return RET_ERROR;
  }
  if (1 != outputs.size()) {
    MS_LOG(ERROR) << "BiasGrad should have one output";
    return RET_ERROR;
  }
  auto *in0 = inputs.front();
  auto *out = outputs.front();
  MS_ASSERT(in0 != nullptr);
  MS_ASSERT(out != nullptr);
  auto inshape = in0->shape();
  int ndim = inshape.size();
  for (int i = 0; i < ndim - 1; i++) {
    inshape[i] = 1;
  }
  out->set_shape(inshape);
  out->set_data_type(in0->data_type());
  out->SetFormat(in0->GetFormat());

  return RET_OK;
}

int ApplyMomentum::InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) {
  if (5 != inputs.size()) {
    MS_LOG(ERROR) << "ApplyMomentum should have at 5 input tensors";
    return RET_ERROR;
  }
  // if (outputs.empty()) {
  //  MS_LOG(ERROR) << "ApplyMomentumCPUKernel error input output size!";
  //  return RET_ERROR;
  //}

  if (inputs[0]->ElementsNum() != inputs[1]->ElementsNum() || inputs[0]->ElementsNum() != inputs[3]->ElementsNum() ||
      inputs[2]->ElementsNum() != 1 || inputs[4]->ElementsNum() != 1) {
    MS_LOG(ERROR) << "error input data size!";
    return RET_ERROR;
  }
  if (!outputs.empty()) {
    auto *out = outputs.front();
    MS_ASSERT(out != nullptr);
    out->set_data_type(inputs[0]->data_type());
    out->SetFormat(inputs[0]->GetFormat());
  }

  return RET_OK;
}

int SoftmaxCrossEntropy::InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) {
  // if (1 != inputs.size()) {
  // MS_LOG(ERROR) << "SoftmaxCrossEntropy should have one input";
  // return RET_ERROR;
  // }
  if (1 > outputs.size()) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropy should have at least one output";
    return RET_ERROR;
  }
  auto *in0 = inputs.front();
  MS_ASSERT(in0 != nullptr);
  auto *out = outputs.front();
  MS_ASSERT(out != nullptr);

  std::vector<int> outshape;
  outshape.push_back(1);
  out->set_shape(outshape);
  out->set_data_type(in0->data_type());

  if (1 < outputs.size()) {
    auto *grads = outputs.at(1);
    MS_ASSERT(grads != nullptr);
    grads->set_shape(in0->shape());
    grads->set_data_type(in0->data_type());
    grads->SetFormat(in0->GetFormat());
  }
  return RET_OK;
};

int Conv2DGradFilter::InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) {
  if (3 != inputs.size()) {
    MS_LOG(ERROR) << "Conv2d Grad Filter should have 3 inputs";
    return RET_ERROR;
  }
  if (1 != outputs.size()) {
    MS_LOG(ERROR) << "Conv2d Grad Filter should have one output";
    return RET_ERROR;
  }

  auto *in = inputs.at(2);
  MS_ASSERT(out != nullptr);

  std::vector<int> output_shape;
  int *out_shape = reinterpret_cast<int *>(in->Data());
  int new_size = in->Size();
  for (int i = 0; i < new_size; i++) output_shape.push_back(out_shape[i]);

  auto *out = outputs.at(0);
  MS_ASSERT(out != nullptr);
  out->set_shape(output_shape);

  return RET_OK;
};

int Conv2DGradInput::InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) {
  if (3 != inputs.size()) {
    MS_LOG(ERROR) << "Conv2d Grad Input should have 3 inputs";
    return RET_ERROR;
  }
  if (1 != outputs.size()) {
    MS_LOG(ERROR) << "Conv2d Grad input should have one output";
    return RET_ERROR;
  }

  auto *in = inputs.at(2);
  MS_ASSERT(out != nullptr);

  std::vector<int> output_shape;
  int *out_shape = reinterpret_cast<int *>(in->Data());
  int new_size = in->Size();
  for (int i = 0; i < new_size; i++) output_shape.push_back(out_shape[i]);

  auto *out = outputs.at(0);
  MS_ASSERT(out != nullptr);
  out->set_shape(output_shape);

  return RET_OK;
};

}  // namespace mindspore::lite
