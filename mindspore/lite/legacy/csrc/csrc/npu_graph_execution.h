/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef NPU_GRAPH_EXECUTION_H
#define NPU_GRAPH_EXECUTION_H

#ifdef USE_HIAI_DDK
#include <memory>
#include <map>
#include "cinclude/ms_collection.h"
#include "csrc/inner_context.h"
#include "csrc/graph_execution.h"
#include "HiAiModelManagerService.h"
namespace mindspore {
namespace predict_c {
class NPUGraphExecution : public GraphExecution {
 public:
  explicit NPUGraphExecution(const char *modelBuf, size_t size, const InnerContext *ctx);

  virtual ~NPUGraphExecution();

  Vector<Tensor *> GetInput() override;
  int Run(const Vector<Tensor *> &inputs, const TensorCallBack &before = nullptr,
          const TensorCallBack &after = nullptr) override;

  int Resize(const Vector<Tensor *> &inputs) override;
  Map<String, Vector<Tensor *>> GetAllOutput() override;
  Vector<Tensor *> GetOutput(const String &nodeName) override;

 private:
  Unique_ptr<hiai::AiModelMngerClient> LoadModelSync(const char *modelBuf, size_t size);

 private:
  NPUContext ctx_;
  Unique_ptr<hiai::AiModelMngerClient> clientSync_{nullptr};

  Vector<hiai::TensorDimension> inputDims;
  Vector<hiai::TensorDimension> outputDims;
  Vector<Unique_ptr<hiai::AiTensor>> deviceInputTensors;
  Vector<Unique_ptr<hiai::AiTensor>> deviceOutputTensors;
};
}  // namespace predict_c
}  // namespace mindspore

#endif
#endif
