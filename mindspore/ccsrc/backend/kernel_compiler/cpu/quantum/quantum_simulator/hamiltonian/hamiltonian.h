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

#ifndef MINDQUANTUM_HAMILTONIAN_HAMILTONIAN_H_
#define MINDQUANTUM_HAMILTONIAN_HAMILTONIAN_H_
#ifndef MQONLY
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/sparse/algo.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/utils.h"
#else
#include "../sparse/algo.h"
#include "../utils.h"
#endif
#include <memory>

namespace mindspore {
namespace kernel {
namespace mindquantum {
using mindspore::kernel::mindquantum::sparse::CsrHdMatrix;
using mindspore::kernel::mindquantum::sparse::SparseHamiltonian;
using mindspore::kernel::mindquantum::sparse::TransposeCsrHdMatrix;

template <typename T>
struct Hamiltonian {
  int64_t how_to_;
  Index n_qubits_;
  VT<PauliTerm<T>> ham_;
  std::shared_ptr<CsrHdMatrix<T>> ham_sparse_main_;
  std::shared_ptr<CsrHdMatrix<T>> ham_sparse_second_;

  Hamiltonian() {}
  Hamiltonian(const VT<PauliTerm<T>> &ham, Index n_qubits, int64_t how_to)
      : how_to_(how_to), n_qubits_(n_qubits), ham_(ham) {
    if (how_to_ == BACKEND) {
      ham_sparse_main_ = SparseHamiltonian(ham_, n_qubits_);
      ham_sparse_second_ = TransposeCsrHdMatrix(ham_sparse_main_);
    }
  }
  Hamiltonian(std::shared_ptr<CsrHdMatrix<T>> csr_mat, Index n_qubits, Index how_to)
      : how_to_(how_to), n_qubits_(n_qubits) {
    ham_sparse_main_ = csr_mat;
  }
};
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDQUANTUM_HAMILTONIAN_HAMILTONIAN_H_
