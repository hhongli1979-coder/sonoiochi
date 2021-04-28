/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_LITE_KERNEL_H_
#define MINDSPORE_LITE_SRC_LITE_KERNEL_H_
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <algorithm>
#include "src/common/utils.h"
#include "src/common/log_util.h"
#ifdef ENABLE_ARM
#include <arm_neon.h>
#endif
#include "nnacl/op_base.h"
#include "src/inner_context.h"
#include "src/tensor.h"
#include "include/errorcode.h"
#include "schema/model_generated.h"
#include "include/context.h"
#include "src/kernel.h"
#include "src/inner_kernel.h"

namespace mindspore::kernel {
enum KERNEL_ARCH { kCPU, kGPU, kAPU, kNPU, kKernelArch_MIN = kCPU, kKernelArch_MAX = kNPU };
static const char *const kBuiltin = "Builtin";

struct KernelKey {
  KERNEL_ARCH arch;
  TypeId data_type;
  int type;
  std::string kernel_arch;
  std::string vendor{kBuiltin};

  bool operator<(const KernelKey &dst) const {
    if (vendor != dst.vendor) {
      return vendor < dst.vendor;
    } else if (kernel_arch != dst.kernel_arch) {
      return kernel_arch < dst.kernel_arch;
    } else if (arch != dst.arch) {
      return arch < dst.arch;
    } else if (data_type != dst.data_type) {
      return data_type < dst.data_type;
    } else {
      return type < dst.type;
    }
  }
};

enum SubGraphType { kNotSubGraph = 0, kCpuFP32SubGraph, kCpuFP16SubGraph, kGpuSubGraph, kNpuSubGraph, kApuSubGraph };

class LiteKernel {
 public:
  LiteKernel() {
    this->in_kernels_.clear();
    this->out_kernels_.clear();
  }

  explicit LiteKernel(Kernel *kernel) {
    this->kernel_ = kernel;
    this->in_kernels_.clear();
    this->out_kernels_.clear();
  }

  explicit LiteKernel(InnerKernel *kernel) {
    this->kernel_ = kernel;
    kernel->set_lite_kernel(this);
    this->in_kernels_.clear();
    this->out_kernels_.clear();
  }

  LiteKernel(OpParameter *parameter, std::vector<lite::Tensor *> in_tensors, std::vector<lite::Tensor *> out_tensors,
             const lite::Context *ctx);

  virtual ~LiteKernel() {
    if (kernel_ != nullptr) {
      free(kernel_);
      kernel_ = nullptr;
    }
  }

  // called while compiling graph
  virtual int Prepare() {
    MS_ASSERT(kernel_ != nullptr);
    return kernel_->Prepare();
  }

  // called before Run
  virtual int PreProcess();

  virtual int Init() {
    return mindspore::lite::RET_OK;
    ;
  }

  virtual int Run() {
    MS_ASSERT(kernel_ != nullptr);
    return kernel_->Run();
  }

  virtual int Run(const KernelCallBack &before, const KernelCallBack &after);

  // called after Run
  virtual int PostProcess();

  virtual int ReSize() {
    MS_ASSERT(kernel_ != nullptr);
    return kernel_->ReSize();
  }

  bool InferFlag() {
    MS_ASSERT(kernel_ != nullptr);
    return kernel_->infer_flag();
  }

  void SetInferFlag(bool flag) {
    MS_ASSERT(kernel_ != nullptr);
    kernel_->set_infer_flag(flag);
  }

  virtual void FindInoutKernels(const std::vector<kernel::LiteKernel *> &scope_kernels);

  OpParameter *op_parameter() const {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<InnerKernel *>(kernel_)->op_parameter();
  }

  std::string name() const {
    MS_ASSERT(kernel_ != nullptr);
    return kernel_->name();
  }

  void set_name(const std::string &name) {
    MS_ASSERT(kernel_ != nullptr);
    kernel_->set_name(name);
  }

  virtual int Train() {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<InnerKernel *>(kernel_)->Train();
  }

  virtual bool IsTrain() const {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<InnerKernel *>(kernel_)->IsTrain();
  }

  virtual int Eval() {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<InnerKernel *>(kernel_)->Eval();
  }

  virtual bool IsEval() const {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<InnerKernel *>(kernel_)->IsEval();
  }

  virtual void set_trainable(bool trainable = true) {
    MS_ASSERT(kernel_ != nullptr);
    static_cast<InnerKernel *>(kernel_)->set_trainable(trainable);
  }

  virtual bool is_trainable() const {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<InnerKernel *>(kernel_)->is_trainable();
  }

  void set_is_model_output(bool is_model_output) { this->is_model_output_ = is_model_output; }

  bool is_model_output() const { return this->is_model_output_; }

  schema::PrimitiveType type() const {
    MS_ASSERT(kernel_ != nullptr);
    return kernel_->type();
  }

  std::string type_str() const { return schema::EnumNamePrimitiveType(this->type()); }

  void set_in_tensors(const std::vector<lite::Tensor *> &in_tensors) {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.vendor == kBuiltin) {
      static_cast<InnerKernel *>(kernel_)->set_in_tensors(in_tensors);
    } else {
      std::vector<mindspore::tensor::MSTensor *> ms_tensors(in_tensors.begin(), in_tensors.end());
      kernel_->set_inputs(ms_tensors);
    }
  }

  void set_out_tensors(const std::vector<lite::Tensor *> &out_tensors) {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.vendor == kBuiltin) {
      static_cast<InnerKernel *>(kernel_)->set_out_tensors(out_tensors);
    } else {
      std::vector<mindspore::tensor::MSTensor *> ms_tensors(out_tensors.begin(), out_tensors.end());
      kernel_->set_outputs(ms_tensors);
    }
  }

  const std::vector<lite::Tensor *> &in_tensors() const {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.vendor == kBuiltin) {
      return static_cast<InnerKernel *>(kernel_)->in_tensors();
    } else {
      auto &ms_tensors = kernel_->inputs();
      mutable_in_tensors_.resize(ms_tensors.size());
      (void)std::transform(ms_tensors.begin(), ms_tensors.end(), mutable_in_tensors_.begin(),
                           [](mindspore::tensor::MSTensor *tensor) { return static_cast<lite::Tensor *>(tensor); });

      return mutable_in_tensors_;
    }
  }

  const std::vector<lite::Tensor *> &out_tensors() const {
    MS_ASSERT(kernel_ != nullptr);
    if (desc_.vendor == kBuiltin) {
      return static_cast<InnerKernel *>(kernel_)->out_tensors();
    } else {
      auto &ms_tensors = kernel_->outputs();
      mutable_out_tensors_.resize(ms_tensors.size());
      (void)std::transform(ms_tensors.begin(), ms_tensors.end(), mutable_out_tensors_.begin(),
                           [](mindspore::tensor::MSTensor *tensor) { return static_cast<lite::Tensor *>(tensor); });
      return mutable_out_tensors_;
    }
  }

  void AddInKernel(LiteKernel *kernel) {
    if (!lite::IsContain(this->in_kernels_, kernel)) {
      this->in_kernels_.emplace_back(kernel);
    }
  }

  void AddOutKernel(LiteKernel *kernel) {
    if (!lite::IsContain(this->out_kernels_, kernel)) {
      this->out_kernels_.emplace_back(kernel);
    }
  }

  void set_in_kernels(const std::vector<LiteKernel *> &kernel) { this->in_kernels_ = kernel; }

  void set_out_kernels(const std::vector<LiteKernel *> &kernel) { this->out_kernels_ = kernel; }

  const std::vector<LiteKernel *> &in_kernels() const { return this->in_kernels_; }

  const std::vector<LiteKernel *> &out_kernels() const { return this->out_kernels_; }

  virtual bool IsReady(const std::vector<lite::Tensor *> &in_tensor);

  virtual void InitOutTensorInitRefCount();

  virtual int FreeInWorkTensor() const;

  KernelKey desc() const { return desc_; }

  void set_desc(const KernelKey kernel_key) { desc_ = kernel_key; }

  SubGraphType subgraph_type() const { return this->subgraph_type_; }

  const lite::InnerContext *Context() const {
    MS_ASSERT(kernel_ != nullptr);
    return static_cast<const lite::InnerContext *>(kernel_->context());
  }

  virtual std::string ToString() const;

  Kernel *kernel() { return kernel_; }

 protected:
  KernelKey desc_;
  // tensor will free in ~lite_session()
  std::vector<LiteKernel *> in_kernels_;
  std::vector<LiteKernel *> out_kernels_;
  mutable std::vector<lite::Tensor *> mutable_in_tensors_;
  mutable std::vector<lite::Tensor *> mutable_out_tensors_;
  bool is_model_output_ = false;
  Kernel *kernel_ = nullptr;
  SubGraphType subgraph_type_ = kNotSubGraph;
};

typedef InnerKernel *(*KernelCreator)(const std::vector<lite::Tensor *> &inputs,
                                      const std::vector<lite::Tensor *> &outputs, OpParameter *parameter,
                                      const lite::Context *ctx, const KernelKey &desc);

template <class T>
kernel::InnerKernel *LiteKernelCreator(const std::vector<lite::Tensor *> &inputs,
                                       const std::vector<lite::Tensor *> &outputs, OpParameter *parameter,
                                       const lite::Context *ctx, const kernel::KernelKey &desc) {
  auto *kernel = new (std::nothrow) T(parameter, inputs, outputs, static_cast<const lite::InnerContext *>(ctx));
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel: " << parameter->name_ << "is nullptr.";
    free(parameter);
    return nullptr;
  }

  auto ret = kernel->Init();
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << parameter->name_;
    delete kernel;
    return nullptr;
  }
  return kernel;
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_INNER_KERNEL_H_
