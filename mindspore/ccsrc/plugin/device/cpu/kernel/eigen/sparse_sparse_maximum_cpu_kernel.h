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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EIGEN_SPARSE_SPARSE_MAXIMUM_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EIGEN_SPARSE_SPARSE_MAXIMUM_CPU_KERNEL_H_
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <utility>
#include <vector>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"
namespace mindspore {
namespace kernel {

class SparseSparseMaximumCpuKernelMod : public DeprecatedNativeCpuKernelMod {
 public:
  SparseSparseMaximumCpuKernelMod() = default;
  ~SparseSparseMaximumCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs,
              const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs,
                    const std::vector<AddressPtr> &outputs);

  template <typename T>
  static void UnionSparseIndicesAndValues(
      const Eigen::TensorMap<
          Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>,
          Eigen::Aligned>
          a_indices_mat,
      const Eigen::TensorMap<
          Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>,
          Eigen::Aligned>
          a_values,
      int64_t a_nnz,
      const Eigen::TensorMap<
          Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>,
          Eigen::Aligned>
          b_indices_mat,
      const Eigen::TensorMap<
          Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>,
          Eigen::Aligned>
          b_values,
      int64_t b_nnz, int num_dims, std::vector<T> *a_augmented_values,
      std::vector<T> *b_augmented_values,
      std::vector<std::pair<bool, int64_t>> *entries_to_copy);

  CNodePtr node_ptr;
};

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EIGEN_SPARSE_SPARSE_MAXIMUM_CPU_KERNEL_H_
