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

#ifndef MINDSPORE_LITE_SRC_EXECUTOR_H_
#define MINDSPORE_LITE_SRC_EXECUTOR_H_

#include <vector>
#include <unordered_map>
#include "src/runtime/inner_allocator.h"
#include "src/lite_kernel.h"
#include "include/lite_session.h"

namespace mindspore::lite {
class Executor {
 public:
  Executor() = default;
  explicit Executor(std::unordered_map<Tensor *, Tensor *> *output_map) : output_tensor_map_(output_map) {}

  virtual ~Executor() {
    if (output_tensor_map_ != nullptr) {
      for (auto pair : *output_tensor_map_) {
        auto isolate_input_tensor = pair.first;
        isolate_input_tensor->set_data(nullptr);
        delete isolate_input_tensor;
      }
    }
  }

  virtual int Prepare(const std::vector<kernel::LiteKernel *> &kernels, const std::vector<Tensor *> &inputs,
                      const std::vector<Tensor *> &outputs, const lite::InnerContext *ctx);

  virtual int Run(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                  const std::vector<kernel::LiteKernel *> &kernels, const KernelCallBack &before = nullptr,
                  const KernelCallBack &after = nullptr);

  virtual int Resize(const std::vector<mindspore::tensor::MSTensor *> &inputs,
                     const std::vector<std::vector<int>> &dims);

 protected:
  void TransferGraphOutput();
  void FreeOutputTensor();

  const lite::InnerContext *ctx_ = nullptr;
  std::unordered_map<Tensor *, Tensor *> isolate_input_map_;
  std::unordered_map<Tensor *, Tensor *> *output_tensor_map_ = nullptr;
};

void ReplaceNodeInTensor(kernel::LiteKernel *kernel, Tensor *old_tensor, Tensor *new_tensor);
int IsolateSubGraphInputs(const std::vector<kernel::LiteKernel *> &all_kernels, kernel::LiteKernel *kernel,
                          std::unordered_map<Tensor *, Tensor *> *isolated_inputs);
int CastTensorInputData(Tensor *dst, Tensor *src, bool support_fp16);
}  // namespace mindspore::lite
#endif
