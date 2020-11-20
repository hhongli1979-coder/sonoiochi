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

#ifndef MINDSPORE_LITE_SRC_SCHEDULER_H_
#define MINDSPORE_LITE_SRC_SCHEDULER_H_

#include <vector>
#include "src/sub_graph_kernel.h"
#include "src/inner_context.h"
#include "include/model.h"
#include "src/ops/primitive_c.h"

namespace mindspore::lite {
class Scheduler {
 public:
  explicit Scheduler(const InnerContext *ctx) { context_ = const_cast<InnerContext *>(ctx); }
  Scheduler(const InnerContext *ctx, lite::Model *model, std::vector<Tensor *> *tensors,
            std::vector<kernel::LiteKernel *> *kernels, std::vector<Tensor *> *graph_input,
            std::vector<Tensor *> *graph_output) {
    context_ = const_cast<InnerContext *>(ctx);
    model_ = model;
    tensors_ = tensors;
    kernels_ = kernels;
    graph_inputs_ = graph_input;
    graph_outputs_ = graph_output;
  }
  ~Scheduler() = default;

  int Schedule();

  static int ReSizeKernels(const std::vector<kernel::LiteKernel *> &kernels);

 protected:
  kernel::LiteKernel *ScheduleNode(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                                   const mindspore::lite::PrimitiveC *primitive, const Model::Node *cnode);

  int BuildKernels();

  static int InferShape(const lite::Model *model, std::vector<Tensor *> *tensors);

  int ConstructSubGraphs();

  kernel::SubGraphKernel *CreateSubGraphKernel(const std::vector<kernel::LiteKernel *> &kernels,
                                               kernel::SubGraphType type);

  static TypeId GetFirstFp32Fp16OrInt8Type(const std::vector<Tensor *> &in_tensors);

  static void SetKernelTensorDataType(kernel::LiteKernel *kernel);

  static kernel::SubGraphType GetKernelSubGraphType(kernel::LiteKernel *kernel);

 protected:
  InnerContext *context_ = nullptr;
  lite::Model *model_ = nullptr;
  std::vector<Tensor *> *tensors_ = nullptr;
  std::vector<kernel::LiteKernel *> *kernels_ = nullptr;
  // graph input tensors
  std::vector<Tensor *> *graph_inputs_ = nullptr;
  // graph output tensors
  std::vector<Tensor *> *graph_outputs_ = nullptr;
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_SRC_SCHEDULER_H_
