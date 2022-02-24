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

#include "plugin/device/cpu/kernel/openblas/solve_triangular_cpu_kernel.h"
#include <vector>
#include <string>
#include <type_traits>
#include "openblas/cblas.h"
#include "openblas/lapack.h"
namespace mindspore {
namespace kernel {
constexpr auto kSolveTriangularInputsNum = 2;
constexpr auto kSolveTriangularOutputsNum = 1;
constexpr auto kAVectorxDimNum = 1;
constexpr auto kAMatrixDimNum = 2;
template <typename T>
void SolveTriangularCpuKernelMod<T>::InitKernel(const CNodePtr &kernel_node) {
  auto A_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto b_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);

  if (A_shape.size() != kAMatrixDimNum || A_shape[kDim0] != A_shape[kDim1]) {
    MS_LOG(EXCEPTION) << "wrong array shape, A should be a squre matrix, but got [" << A_shape[kDim0] << " X "
                      << A_shape[kDim1] << "]";
  }
  m_ = A_shape[kDim0];

  if (b_shape.size() != kAVectorxDimNum && b_shape.size() != kAMatrixDimNum) {
    MS_LOG(EXCEPTION) << "wrong array shape, b should be 1D or 2D, but got [" << b_shape.size() << "] dimensions";
  }
  if (SizeToInt(b_shape[kDim0]) != m_) {
    MS_LOG(EXCEPTION) << "wrong array shape, b should match the shape of A, excepted [" << m_ << "] but got ["
                      << b_shape[kDim0] << "]";
  }
  if (b_shape.size() == kAVectorxDimNum || (b_shape.size() == kAMatrixDimNum && b_shape[kDim1] == 1)) {
    n_ = 1;
  } else {
    n_ = b_shape[kDim1];
  }
  auto lower = AnfAlgo::GetNodeAttr<bool>(kernel_node, LOWER);
  if (lower) {
    uplo_ = CblasLower;
  } else {
    uplo_ = CblasUpper;
  }

  auto unit_diagonal = AnfAlgo::GetNodeAttr<bool>(kernel_node, UNIT_DIAGONAL);
  if (unit_diagonal) {
    diag_ = CblasUnit;
  } else {
    diag_ = CblasNonUnit;
  }

  const std::string trans = AnfAlgo::GetNodeAttr<std::string>(kernel_node, TRANS);
  if (trans == "N") {
    transa_ = CblasNoTrans;
  } else if (trans == "T") {
    transa_ = CblasTrans;
  } else {
    MS_LOG(EXCEPTION) << "trans should be in [N, T], but got [" << trans << "]";
  }
}

template <typename T>
bool SolveTriangularCpuKernelMod<T>::Launch(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &workspace,
                                            const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSolveTriangularInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSolveTriangularOutputsNum, kernel_name_);

  auto A_addr = reinterpret_cast<T *>(inputs[0]->addr);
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

  if constexpr (std::is_same_v<T, float>) {
    cblas_strsm(order_, side_, uplo_, transa_, diag_, m_, n_, alpha_, A_addr, m_, output_addr, n_);
  } else {
    cblas_dtrsm(order_, side_, uplo_, transa_, diag_, m_, n_, alpha_, A_addr, m_, output_addr, n_);
  }

  return true;
}
}  // namespace kernel
}  // namespace mindspore
