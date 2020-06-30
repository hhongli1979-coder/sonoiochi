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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_LITE_KERNEL_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_LITE_KERNEL_H_
#include <vector>
#include <string>
#include "kernel/kernel_mod.h"
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "utils/context/ms_context.h"
#include "mindspore/lite/src/context.h"
#include "mindspore/lite/src/ir/tensor.h"
#include "mindspore/lite/src/backend/arm/opclib/op_attribute.h"

using mindspore::kernel::AddressPtr;
namespace mindspore::kernel {
enum OP_ARCH { kCPU, kGPU, kNPU, kInferShape };
struct KernelDesc {
  OP_ARCH arch;
  lite::OpT type;

  bool operator<(const KernelDesc &dst) const {
    if (arch != dst.arch) {
      return arch < dst.arch;
    } else {
      return type < dst.type;
    }
  }
};

class LiteKernelMod : public KernelMod {
 public:
  explicit LiteKernelMod(OpParameter *opParameter, const std::vector<tensor::Tensor *> &inputs,
                         const std::vector<tensor::Tensor *> &outputs)
      : opParameter(opParameter) {
    SetInputs(inputs);
    SetOutputs(outputs);
  };

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return false;
  };

  const std::vector<size_t> &GetInputSizeList() const override { return {}; }

  const std::vector<size_t> &GetOutputSizeList() const override { return {}; }

  const std::vector<size_t> &GetWorkspaceSizeList() const override { return {}; }

  virtual int Init() = 0;
  virtual int InferShape() { return -1; }
  virtual int ReSize() { return -1; }
  virtual int Run() { return -1; }

  std::string name() { return this->opParameter->name; }

  lite::OpT type() { return (lite::OpT)this->opParameter->type; }

  std::string type_str() { return lite::EnumNameOpT((lite::OpT)this->opParameter->type); }

  void SetInputs(const std::vector<tensor::Tensor *> inputs) { this->inputs_ = inputs; }

  void SetOutputs(const std::vector<tensor::Tensor *> outputs) { this->outputs_ = outputs; }

  std::vector<tensor::Tensor *> &GetInputs() { return this->inputs_; }

  std::vector<tensor::Tensor *> &GetOutputs() { return this->outputs_; }

 protected:
  const KernelDesc *desc;
  OpParameter *opParameter;
  std::vector<tensor::Tensor *> inputs_;
  std::vector<tensor::Tensor *> outputs_;
  std::vector<LiteKernelMod *> in_kernel_;
  std::vector<LiteKernelMod *> out_kernel_;
};

typedef LiteKernelMod *(*KernelCreator)(const std::vector<tensor::Tensor *> &inputs,
                                        const std::vector<tensor::Tensor *> &outputs, const OpParameter *opParameter,
                                        const device::Context *ctx, const KernelDesc &desc);

// typedef LiteKernelMod *(*KernelCreator)(const std::vector<tensor::Tensor *> &inputs,
//                                        const std::vector<tensor::Tensor *> &outputs, const CNodePtr &node,
//                                        const device::Context *ctx, const KernelDesc &desc);

class LiteKernelModUtil {
  int SetInput(LiteKernelMod &kernelMod, std::vector<tensor::Tensor *> inputs);
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_LITE_KERNEL_H_
