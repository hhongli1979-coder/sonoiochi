/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef AICPU_KERNELS_NORMALIZED_BUCKETIZE_H_
#define AICPU_KERNELS_NORMALIZED_BUCKETIZE_H_

#include <vector>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class BucketizeCPUKernel : public CPUKernel {
 public:
  BucketizeCPUKernel() = default;
  ~BucketizeCPUKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
 protected:
  std::vector<size_t> input_shape_;
  std::vector<size_t> output_shape_;
  std::vector<float> boundaries;
  TypeId dtype_{kTypeUnknown};

  template <typename T>  
  uint32_t BucketizeCompute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
};

MS_REG_CPU_KERNEL(Bucketize, KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
                  BucketizeCPUKernel);

MS_REG_CPU_KERNEL(Bucketize, KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
                  BucketizeCPUKernel);

MS_REG_CPU_KERNEL(Bucketize, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt32),
                  BucketizeCPUKernel);

MS_REG_CPU_KERNEL(Bucketize, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt32),
                  BucketizeCPUKernel);

}  // namespace kernel
}  // namespace mindspore
#endif