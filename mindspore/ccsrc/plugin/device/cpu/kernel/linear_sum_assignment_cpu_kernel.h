/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_LINEAR_SUM_ASSIGNMENT_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_LINEAR_SUM_ASSIGNMENT_CPU_KERNEL_H_

#include <vector>
#include <complex>
#include <utility>
#include <map>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class LinearSumAssignmentCpuKernelMod : public NativeCpuKernelMod,
                                        public MatchKernelHelper<LinearSumAssignmentCpuKernelMod> {
 public:
  LinearSumAssignmentCpuKernelMod() = default;
  ~LinearSumAssignmentCpuKernelMod() override = default;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }

  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
  std::vector<int64_t> cost_matrix_shape_;

  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                    const std::vector<AddressPtr> &outputs);

  template <typename T>
  std::vector<int64_t> argsort_iter(const std::vector<T> &v);

  template <typename T>
  int64_t augmenting_path(int64_t nc, T *cost, std::vector<T> *u, std::vector<T> *v, std::vector<int64_t> *path,
                          std::vector<int64_t> *row4col, std::vector<T> *shortestPathCosts, int64_t i,
                          std::vector<bool> *SR, std::vector<bool> *SC, std::vector<int64_t> *remaining, T *p_minVal);

  template <typename T>
  bool solve(int64_t nr, int64_t nc, int64_t raw_rc, T *cost, bool maximize, int64_t *a, int64_t *b);

  template <typename T>
  bool postProcess(int64_t *a, int64_t *b, const std::vector<int64_t> &col4row, bool transpose, int nr, int nc,
                   int element_num);
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_LINEAR_SUM_ASSIGNMENT_CPU_KERNEL_H_
