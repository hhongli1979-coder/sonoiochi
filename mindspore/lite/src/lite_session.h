/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_
#define MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_

#include "src/lite_kernel.h"
#include "src/context.h"
#include "src/executor.h"

#include "mindspore/lite/schema/inner/ms_generated.h"
#include "mindspore/lite/include/lite_inference.h"

namespace mindspore::lite::inference {

class LiteInferenceSession : public Session {
 public:
  LiteInferenceSession();
  ~LiteInferenceSession();
  int Init(mindspore::lite::Context *context);
  int CompileGraph(const mindspore::lite::GraphDef *graphdef);
  std::vector<kernel::LiteKernelMod *> GetKernels() const;
  std::vector<tensor::Tensor *> &GetInputs() { return this->inTensors; }
  std::vector<tensor::Tensor *> &GetOutputs() { return this->outTensors; }

  std::vector<mindspore::inference::MSTensor *> RunGraph(const std::vector<mindspore::inference::MSTensor *> &inputs) {
    // TODO: check input
    std::cout << inputs.size() << ", inTensors " << inTensors.size() << std::endl;
    for (size_t i = 0; i < inputs.size(); i++) {
      inTensors[i]->SetData(inputs[i]->MutableData());
    }
    // reset refcount
    ExecuteKernels(kernels, context_->allocator.get());
    // TODO: copy output
    std::vector<mindspore::inference::MSTensor *> out;
    for (auto t : outTensors) {
      auto outTensor = mindspore::inference::MSTensor::CreateTensor(t->data_type(), t->shape());
      memcpy(outTensor->MutableData(), t->MutableData(), t->size());
      out.push_back(outTensor);
    }
    // std::vector<tensor::Tensor *> outputTensor = outTensors;

    // Tensor(std::shared_ptr<tensor::Tensor> tensor_ptr);

    return out;
  }

 protected:
  int CompileGraph(const lite::SubGraphDef *subGraphDef, mindspore::lite::Context *context);
  int ConvertTensors(const lite::SubGraphDef *subGraphDef);
  int ConvertKernels(const lite::SubGraphDef *subGraphDef, mindspore::lite::Context *context);
  int InitGraphInOutTensor(const lite::SubGraphDef *subGraphDef);
  int SortKernels();

 protected:
  std::vector<kernel::LiteKernelMod *> kernels;
  std::vector<tensor::Tensor *> tensors;
  std::vector<tensor::Tensor *> inTensors;
  std::vector<tensor::Tensor *> outTensors;
  mindspore::lite::Context *context_;
};

}  // namespace mindspore::lite::inference

#endif  // MINDSPORE_CCSRC_DEVICE_CPU_ARM_GRAPH_H_
