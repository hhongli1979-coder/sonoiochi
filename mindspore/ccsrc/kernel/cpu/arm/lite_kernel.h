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

struct OpParameter {
  char *name{};
  lite::OpT type{};
};

class LiteKernelMod : public KernelMod {
 public:
  explicit LiteKernelMod(OpParameter *opParameter) : opParameter(opParameter){};
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return false;
  };
  const std::vector<size_t> &GetInputSizeList() const override {
    auto *ret = new std::vector<size_t>(0);
    return *ret;
  }

  const std::vector<size_t> &GetOutputSizeList() const override {
    auto *ret = new std::vector<size_t>(0);
    return *ret;
  }

  const std::vector<size_t> &GetWorkspaceSizeList() const override {
    auto *ret = new std::vector<size_t>(0);
    return *ret;
  }

  virtual int Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) {
    for (auto *tensor : inputs) {
      auto *data = tensor->Data();
      if (nullptr != data) {
        auto ret = tensor->MallocData();
        if (0 != ret) {
          MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
          return ret;
        }
        (void)memcpy(tensor->Data(), data, tensor->Size());
        // do not free data, free by tensorDef
      }
      this->inputs_.emplace_back(tensor);
    }
    for (auto *tensor : outputs) {
      this->outputs_.emplace_back(tensor);
    }
    return 1;
  }

  virtual int InferShape() { return -1; }
  virtual int ReSize() { return -1; }
  virtual int Run() { return -1; }

  std::string name() { return this->opParameter->name; }

  lite::OpT type() { return this->opParameter->type; }

  std::string type_str() { return lite::EnumNameOpT(this->opParameter->type); }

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
                                        const std::vector<tensor::Tensor *> &outputs, const lite::OpDef &opDef,
                                        const device::Context *ctx, const KernelDesc &desc);

// typedef LiteKernelMod *(*KernelCreator)(const std::vector<tensor::Tensor *> &inputs,
//                                        const std::vector<tensor::Tensor *> &outputs, const CNodePtr &node,
//                                        const device::Context *ctx, const KernelDesc &desc);

class LiteKernelModUtil {
  int SetInput(LiteKernelMod &kernelMod, std::vector<tensor::Tensor *> inputs);
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_LITE_KERNEL_H_
