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
#ifndef MINDSPORE_CCSRC_KERNEL_LITE_KERNEL_H_
#define MINDSPORE_CCSRC_KERNEL_LITE_KERNEL_H_
#include <vector>
#include <string>
#include "kernel/kernel_mod.h"
#include "tools/lite/schema/inner/ms_generated.h"
#include "utils/context/ms_context.h"
#include "ir/lite/tensor.h"

using mindspore::kernel::AddressPtr;
namespace mindspore::kernel::cpu::arm {
struct LiteKernel {
  void Init(lite::OpDef def);
  std::vector<tensor::Tensor *> inputs_;
  std::vector<tensor::Tensor *> outputs_;
  std::vector<LiteKernel *> in_kernel_;
  std::vector<LiteKernel *> out_kernel_;
  void Run();
  void InferShape();
};

class LiteKernelMod : public KernelMod {
 public:
  virtual void InitKernel(const CNodePtr &kernel_node, MsContext ctx) = 0;
  virtual void InitKernel(const lite::OpDef *kernel_node) = 0;
  virtual bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                      const std::vector<AddressPtr> &outputs, void *stream_ptr) = 0;
  virtual int InferShape() = 0;
  virtual int ReSize() = 0;
  LiteKernel *GetKernel() { return this->kernel; }

 private:
  std::string type_;
  std::string name_;
  LiteKernel *kernel;
};

class LiteKernelModUtil {
  int SetInput(LiteKernelMod &kernelMod, std::vector<tensor::Tensor *> inputs);
};
}  // namespace mindspore::kernel::cpu::arm

#endif  // MINDSPORE_CCSRC_KERNEL_LITE_KERNEL_H_
