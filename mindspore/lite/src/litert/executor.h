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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_EXECUTOR_H_
#define MINDSPORE_LITE_SRC_RUNTIME_EXECUTOR_H_

#include <vector>
#include <unordered_map>
#include "src/litert/inner_allocator.h"
#include "src/litert/kernel_exec.h"

namespace mindspore::lite {
class Executor {
 public:
  Executor() = default;
  explicit Executor(std::unordered_map<Tensor *, Tensor *> *output_map,
                    std::unordered_map<Tensor *, Tensor *> *input_map)
      : isolate_output_map_(output_map), isolate_input_map_(input_map) {}

  virtual ~Executor() {
    if (isolate_output_map_ != nullptr) {
      for (auto pair : *isolate_output_map_) {
        auto isolate_input_tensor = pair.first;
        isolate_input_tensor->set_data(nullptr);
        delete isolate_input_tensor;
      }
    }
  }

  virtual int Prepare(const std::vector<kernel::KernelExec *> &kernels, const std::vector<Tensor *> &inputs,
                      const std::vector<Tensor *> &outputs, lite::InnerContext *ctx);

  virtual int Run(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                  const std::vector<kernel::KernelExec *> &kernels, const KernelCallBack &before = nullptr,
                  const KernelCallBack &after = nullptr);

  virtual int Resize(const std::vector<Tensor *> &inputs, const std::vector<std::vector<int>> &dims);

 protected:
  int TransferGraphOutput();
  void FreeOutputTensor();

  lite::InnerContext *ctx_ = nullptr;
  std::unordered_map<Tensor *, Tensor *> *isolate_output_map_ = nullptr;
  std::unordered_map<Tensor *, Tensor *> *isolate_input_map_ = nullptr;
};

int IsolateSubGraphInputs(const std::vector<kernel::KernelExec *> &all_kernels, kernel::KernelExec *kernel,
                          std::unordered_map<Tensor *, Tensor *> *isolated_inputs, lite::InnerContext *ctx);
}  // namespace mindspore::lite
#endif
