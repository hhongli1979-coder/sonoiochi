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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EIGEN_SPARSE_MATRIX_SPARSE_MAT_MUL_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EIGEN_SPARSE_MATRIX_SPARSE_MAT_MUL_CPU_KERNEL_H_

#include <vector>
#include <utility>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"
#include "Eigen/SparseCore"
#include "Eigen/Core"

namespace mindspore {
namespace kernel {
class SparseMatrixSparseMatMulCpuKernelMod : public DeprecatedNativeCpuKernelMod {
 public:
  SparseMatrixSparseMatMulCpuKernelMod() = default;
  ~SparseMatrixSparseMatMulCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename indiceT, typename valueT>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs);

  template <typename indiceT, typename valueT>
  void Compute(const std::vector<kernel::AddressPtr> &inputs,
               Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT> *results, int64_t *results_nnz);

  using SparseMatrixSparseMatMulFunc =
    std::function<bool(SparseMatrixSparseMatMulCpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
  static std::vector<std::pair<KernelAttr, SparseMatrixSparseMatMulFunc>> func_list_;
  SparseMatrixSparseMatMulFunc kernel_func_;

  template <typename T>
  bool CheckMatMul(const std::vector<AddressPtr> &inputs);

  // create eigen sparsematrix with eigen::map
  template <typename indiceT, typename valueT>
  Eigen::Ref<const Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT>> CreateEigenSparseMatrix(
    indiceT rows, indiceT cols, int64_t nnz, indiceT *row_pointers, indiceT *col_indices, valueT *values,
    bool transpose, bool adjoint);

  int64_t batch_size_{0};
  TypeId indice_type_{kTypeUnknown};
  TypeId value_type_{kTypeUnknown};
  bool transpose_a_{false};
  bool transpose_b_{false};
  bool adjoint_a_{false};
  bool adjoint_b_{false};
  int64_t rank_{0};
  int64_t x1_row_{0};
  int64_t x1_col_{0};
  int64_t x2_row_{0};
  int64_t x2_col_{0};
  CNodeWeakPtr node_wpt_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EIGEN_SPARSE_MATRIX_SPARSE_MAT_MUL_CPU_KERNEL_H_
