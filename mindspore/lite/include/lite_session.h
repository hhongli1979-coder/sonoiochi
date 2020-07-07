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

#ifndef MINDSPORE_INCLUDE_MS_LITE_INFERENCE_H
#define MINDSPORE_INCLUDE_MS_LITE_INFERENCE_H

#include <memory>
#include <vector>
#include <string>
#include "include/ms_tensor.h"
#include "include/model.h"
#include "include/context.h"
#include "schema/anf_ir_generated.h"

namespace mindspore {
namespace kernel {
class LiteKernel;
}
namespace lite {
using GraphId = int32_t;
#define InvalidGraphId -1

class MS_API LiteSession {
 public:
  static LiteSession *CreateSession(lite::Context *context);

  virtual GraphId CompileGraph(const Model *model);

  virtual std::vector<tensor::MSTensor *> GetInputs(GraphId &graphId);

  virtual std::vector<mindspore::tensor::MSTensor *> RunGraph(GraphId &graphId);

  virtual std::vector<tensor::MSTensor *> GetOutputs(GraphId &graphId);

 protected:
  LiteSession(lite::Context *context) : context(context){};

  virtual ~LiteSession() = default;

  void Init();

 protected:
  lite::Context *context = nullptr;
  std::vector<kernel::LiteKernel *> kernels;
  //  std::vector<tensor::Tensor *> tensors;
};
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_INCLUDE_MS_LITE_INFERENCE_H
