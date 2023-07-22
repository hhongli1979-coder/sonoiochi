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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_OPENCL_KERNEL_INSTANCE_NORM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_OPENCL_KERNEL_INSTANCE_NORM_H_
#include "src/litert/kernel/opencl/opencl_kernel.h"

namespace mindspore::kernel {
class InstanceNormOpenCLKernel : public OpenCLKernel {
 public:
  using OpenCLKernel::OpenCLKernel;

  ~InstanceNormOpenCLKernel() override = default;

  int Run() override;
  int Prepare() override;
  int CheckSpecs() override;
  int SetConstArgs() override;
  int SetGlobalLocal() override;

 private:
  bool MemoryCopy(const lite::Tensor &lite_tensor, const size_t &memory_size, void *memory_ptr);
  int InitWeight();

 protected:
  bool use_fp16_enable_ = false;
  float epsilon_ = 0;
  void *scale_ = nullptr;
  void *bias_ = nullptr;
  void *mean_ = nullptr;
  void *var_ = nullptr;
  cl::Kernel kernel_;
  cl::Kernel kernel_mean_var_;
  cl::NDRange global_mean_var_, local_mean_var_;
  cl_int4 in_shape_{};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_OPENCL_KERNEL_INSTANCE_NORM_H_
