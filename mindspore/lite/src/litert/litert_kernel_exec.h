/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_LITERT_LITERT_KERNEL_EXEC_H_
#define MINDSPORE_LITE_SRC_LITERT_LITERT_KERNEL_EXEC_H_
#include "src/executor/kernel_exec.h"

using mindspore::infer::Abstractkernel;
using mindspore::lite::KernelCallBack;

namespace mindspore::kernel {
class LiteRTKernelExec : public KernelExec {
 public:
  LiteRTKernelExec(std::string name, const PrimitiveType &type) : KernelExec(std::move(name), type) {}

  LiteRTKernelExec(std::string name, const schema::PrimitiveType &fb_type)
      : KernelExec(std::move(name), PrimitiveType(fb_type)) {
    this->in_kernels_.clear();
    this->out_kernels_.clear();
  }

  explicit LiteRTKernelExec(const std::shared_ptr<Kernel> &kernel)
      : KernelExec(kernel->name(), PrimitiveType(kernel->type())) {
    this->kernel_ = kernel;
  }

  ~LiteRTKernelExec() override = default;

  virtual int Train() {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.provider == kBuiltin) {
      return std::static_pointer_cast<Abstractkernel>(kernel_)->Train();
    }
    return mindspore::lite::RET_OK;
  }

  virtual bool IsTrain() const {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.provider == kBuiltin) {
      return std::static_pointer_cast<Abstractkernel>(kernel_)->IsTrain();
    }
    return false;
  }

  virtual int Eval() {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.provider == kBuiltin) {
      return std::static_pointer_cast<Abstractkernel>(kernel_)->Eval();
    }
    return mindspore::lite::RET_OK;
  }

  virtual bool IsEval() const {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.provider == kBuiltin) {
      return std::static_pointer_cast<Abstractkernel>(kernel_)->IsEval();
    }
    return false;
  }

  virtual void SetTrainable(bool trainable = true) {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.provider == kBuiltin) {
      std::static_pointer_cast<Abstractkernel>(kernel_)->SetTrainable(trainable);
    }
  }

  virtual bool IsTrainable() const {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.provider == kBuiltin) {
      return std::static_pointer_cast<Abstractkernel>(kernel_)->IsTrainable();
    }
    return false;
  }

  void SetOpenGLTextureEnable(bool enable) { enable_gl_texture_ = enable; }

  bool GetOpenGLTextureEnable() const { return enable_gl_texture_; }

 protected:
  bool enable_gl_texture_ = false;
};

typedef LiteKernel *(*KernelCreator)(const std::vector<InferTensor *> &inputs,
                                     const std::vector<InferTensor *> &outputs, OpParameter *parameter,
                                     const InferContext *ctx, const KernelKey &desc);

template <class T>
LiteKernel *LiteKernelCreator(const std::vector<InferTensor *> &inputs, const std::vector<InferTensor *> &outputs,
                              OpParameter *parameter, const InferContext *ctx, const kernel::KernelKey &desc) {
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "parameter is nullptr.";
    return nullptr;
  }
  if (desc.data_type == kTypeUnknown) {
    MS_LOG(WARNING) << "desc data_type is unknown.";
  }
  auto *kernel = new (std::nothrow) T(parameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel: " << parameter->name_ << "is nullptr.";
    free(parameter);
    return nullptr;
  }
  return kernel;
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_LITERT_LITERT_KERNEL_EXEC_H_
