/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/openblas/matrix_triangular_solve_cpu_kernel.h"
#include <vector>
#include <string>
#include <algorithm>
#include <type_traits>
#include "openblas/cblas.h"
#include "openblas/lapack.h"
namespace mindspore {
namespace kernel {
constexpr auto kSolveTriangularInputsNum = 2;
constexpr auto kSolveTriangularOutputsNum = 1;
constexpr size_t kRowIndex = 2;
constexpr size_t kColIndex = 1;
void MatrixTriangularSolveCpuKernelMod::InitShape(const CNodePtr &kernel_node) {
  auto a_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto b_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  // Since the shape check is done in frontend, we can suppose that the shape of a, b here is valid.
  size_t a_dims = a_shape.size();
  size_t aRowIndex = a_dims - kRowIndex;
  m_ = a_shape[aRowIndex];
  size_t b_sims = b_shape.size();
  bool vector_b = b_sims == a_dims - 1;
  if (vector_b) {
    n_ = 1;
  } else {
    n_ = b_shape[b_sims - 1];
  }
  batch_ = 1;
  for (size_t batch = 0; batch < a_dims - kRowIndex; ++batch) {
    batch_ *= a_shape[batch];
  }
}

void MatrixTriangularSolveCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  InitShape(kernel_node);
  if (common::AnfAlgo::HasNodeAttr(ADJOINT, kernel_node)) {
    // MatrixTriangularSolve attribute
    bool trans = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, ADJOINT);
    transa_ = trans ? CblasNoTrans : CblasTrans;
    if (common::AnfAlgo::HasNodeAttr(TRANS, kernel_node)) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', the attribute 'adjoint' and 'trans' could not exist at the same time.";
    }
  } else {
    auto lower = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, LOWER);
    uplo_ = lower ? CblasLower : CblasUpper;
    auto unit_diagonal = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, UNIT_DIAGONAL);
    diag_ = unit_diagonal ? CblasUnit : CblasNonUnit;
    const std::string trans = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, TRANS);
    if (trans == "N") {
      transa_ = CblasNoTrans;
    } else if (trans == "T") {
      transa_ = CblasTrans;
    } else if (trans == "C") {
      transa_ = CblasTrans;
    } else {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', 'trans' should be in ['N', 'T', 'C'], but got [" << trans
                        << "].";
    }
  }

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "SolveTriangular does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

template <typename T>
bool MatrixTriangularSolveCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                     const std::vector<AddressPtr> &,
                                                     const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSolveTriangularInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSolveTriangularOutputsNum, kernel_name_);

  auto a_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto b_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  if (inputs[1]->size != outputs[0]->size) {
    MS_LOG(EXCEPTION) << "the size of matrix b mismatch output size. should be b_size == output_size, but got b_size="
                      << inputs[1]->size << " output_size= " << outputs[0]->size << ".";
  }

  if (memcpy_s(output_addr, outputs[0]->size, b_addr, inputs[1]->size) != EOK) {
    MS_LOG(ERROR) << "memcpy error: ih_bd_weight to hh_fd_weight";
    return false;
  }

  size_t a_batch_size = m_ * m_;
  size_t output_batch_size = m_ * n_;

  const T alpha = 1;

  for (size_t i = 0; i < batch_; ++i) {
    T *a_batch_addr = a_addr + i * a_batch_size;
    T *output_batch_addr = output_addr + i * output_batch_size;

    if constexpr (std::is_same_v<T, float>) {
      cblas_strsm(order_, side_, uplo_, transa_, diag_, m_, n_, alpha, a_batch_addr, m_, output_batch_addr, n_);
    } else {
      cblas_dtrsm(order_, side_, uplo_, transa_, diag_, m_, n_, alpha, a_batch_addr, m_, output_batch_addr, n_);
    }
  }

  return true;
}

std::vector<std::pair<KernelAttr, MatrixTriangularSolveCpuKernelMod::MatrixTriangularSolveFunc>>
  MatrixTriangularSolveCpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &MatrixTriangularSolveCpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &MatrixTriangularSolveCpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> MatrixTriangularSolveCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, MatrixTriangularSolveFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SolveTriangular, MatrixTriangularSolveCpuKernelMod);
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, MatrixTriangularSolve, MatrixTriangularSolveCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
