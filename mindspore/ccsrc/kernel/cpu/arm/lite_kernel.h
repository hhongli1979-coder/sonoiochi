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
#include "device/cpu/arm/context.h"
#include "ir/lite/tensor.h"

using mindspore::kernel::AddressPtr;
namespace mindspore::kernel::cpu::arm {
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

struct OpParameter {
  char *name;
};

class LiteKernelMod : public KernelMod {
 public:
  explicit LiteKernelMod(OpParameter *opParameter) : opParameter(opParameter){};
  virtual bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                      const std::vector<AddressPtr> &outputs, void *stream_ptr) { return false; };
  virtual const std::vector<size_t> &GetInputSizeList() const override {
    std::vector<size_t> ret;
    return std::move(ret);
  }
  virtual const std::vector<size_t> &GetOutputSizeList() const override {
    std::vector<size_t> ret;
    return std::move(ret);
  }
  virtual const std::vector<size_t> &GetWorkspaceSizeList() const override {
    std::vector<size_t> ret;
    return std::move(ret);
  }
  virtual int Init(const std::vector<const tensor::Tensor *> &inputs,
                   const std::vector<const tensor::Tensor *> &outputs) { return -1; };
  virtual int InferShape() { return -1; };
  virtual int ReSize() { return -1; };
  virtual void Run() {};

 private:
  const KernelDesc *desc;
  OpParameter *opParameter;
  std::vector<tensor::Tensor *> inputs_;
  std::vector<tensor::Tensor *> outputs_;
  std::vector<LiteKernelMod *> in_kernel_;
  std::vector<LiteKernelMod *> out_kernel_;
};

typedef LiteKernelMod *(*KernelCreator)(const std::vector<const tensor::Tensor *> inputs,
                                        const std::vector<const tensor::Tensor *> outputs, const lite::OpDef &opDef,
                                        const device::cpu::arm::Context *ctx, const KernelDesc &desc);

// typedef LiteKernelMod *(*KernelCreator)(const std::vector<tensor::Tensor *> &inputs,
//                                        const std::vector<tensor::Tensor *> &outputs, const CNodePtr &node,
//                                        const device::cpu::arm::Context *ctx, const KernelDesc &desc);

class LiteKernelModUtil {
  int SetInput(LiteKernelMod &kernelMod, std::vector<tensor::Tensor *> inputs);
};
}  // namespace mindspore::kernel::cpu::arm

#endif  // MINDSPORE_CCSRC_KERNEL_LITE_KERNEL_H_
