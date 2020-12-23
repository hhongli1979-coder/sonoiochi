/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CONV2D_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CONV2D_CPU_KERNEL_H_
#ifndef ENABLE_X86_64_SSE
#include <vector>
#include <memory>
#include "backend/kernel_compiler/cpu/mkldnn/mkl_cpu_kernel.h"
#include "backend/kernel_compiler/cpu/nnacl/conv_fp32.h"
#include "backend/kernel_compiler/cpu/nnacl/matmul_fp32.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_cpu_kernel.h"
#include "backend/session/session_context.h"

namespace mindspore {
namespace kernel {
class Conv2dCPUKernel : public MKLCPUKernel {
 public:
  Conv2dCPUKernel() = default;
  ~Conv2dCPUKernel() override;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  int RunImpl(int task_id);

 private:
  ConvParameter *conv_param_ = nullptr;
  ConvQuantArg *conv_quant_arg_ = nullptr;
  std::vector<size_t> src_shape;
  std::vector<size_t> weight_shape;
  std::vector<size_t> dst_shape;
  size_t group_size;
  float *packed_weight_ = nullptr;
  float *packed_input_ = nullptr;
  float *col_major_input_ = nullptr;
  void *bias_data_ = nullptr;
  float *weight_cmp_ = nullptr;

  float* src_ptr = nullptr;
  float* kernel_ptr = nullptr;
  float* dst_ptr = nullptr;
  size_t thread_count_ = 1;
  std::shared_ptr<session::Context> ctx;
 private:
  void FreeTmpBuffer();
};

MS_REG_CPU_KERNEL(
  Conv2D,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
  Conv2dCPUKernel);
}  // namespace kernel
}  // namespace mindspore

#endif
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CONV2D_CPU_KERNEL_H_
