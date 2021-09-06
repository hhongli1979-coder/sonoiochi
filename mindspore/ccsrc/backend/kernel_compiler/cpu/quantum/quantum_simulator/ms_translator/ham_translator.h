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
#ifndef MINDQUANTUM_MS_TRANSLATOR_HAM_TRANSLATOR_H_
#define MINDQUANTUM_MS_TRANSLATOR_HAM_TRANSLATOR_H_
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/hamiltonian/hamiltonian.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/utils.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/sparse/algo.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
namespace mindquantum {
template <typename T>
VT<Hamiltonian<T>> GetHamiltonianFromMS(const CNodePtr &kernel_node) {
  auto n_qubits = AnfAlgo::GetNodeAttr<Index>(kernel_node, kNQubits);
  auto hams_pauli_coeff = AnfAlgo::GetNodeAttr<VVT<T>>(kernel_node, kHamsPauliCoeff);
  auto hams_pauli_word = AnfAlgo::GetNodeAttr<VVT<VS>>(kernel_node, kHamsPauliWord);
  auto hams_pauli_qubit = AnfAlgo::GetNodeAttr<VVVT<Index>>(kernel_node, kHamsPauliQubit);
  auto how_to = AnfAlgo::GetNodeAttr<VT<Index>>(kernel_node, kHowTo);
  auto hams_sparse_data = AnfAlgo::GetNodeAttr<VVVT<T>>(kernel_node, kHamsSparseData);
  auto hams_sparse_indptr = AnfAlgo::GetNodeAttr<VVT<Index>>(kernel_node, kHamsSparseIndptr);
  auto hams_sparse_indice = AnfAlgo::GetNodeAttr<VVT<Index>>(kernel_node, kHamsSparseIndice);
  VT<Hamiltonian<T>> out(how_to.size());
  for (Index i = 0; i < static_cast<Index>(how_to.size()); i++) {
    if (how_to[i] != FRONTEND) {
      VT<PauliTerm<T>> terms;
      for (Index j = 0; j < static_cast<Index>(hams_pauli_coeff[i].size()); j++) {
        VT<PauliWord> pw;
        for (Index k = 0; k < static_cast<Index>(hams_pauli_word[i][j].size()); k++) {
          pw.push_back(std::make_pair(static_cast<Index>(hams_pauli_qubit[i][j][k]), hams_pauli_word[i][j][k].at(0)));
        }
        terms.push_back(std::make_pair(pw, hams_pauli_coeff[i][j]));
      }
      out.push_back(Hamiltonian<T>(terms, n_qubits, how_to[i]));
    } else {
      auto &real = hams_sparse_data[i][0];
      auto &imag = hams_sparse_data[i][1];
      auto &indptr = hams_sparse_indptr[i];
      auto &indices = hams_sparse_indice[i];
      Index dim = (1UL << n_qubits);
      Index nnz = real.size();
      CTP<T> data_ = reinterpret_cast<CTP<T>>(malloc(sizeof(CT<T>) * nnz));
      Index *indices_ = reinterpret_cast<Index *>(malloc(sizeof(Index) * nnz));
      Index *indptr_ = reinterpret_cast<Index *>(malloc(sizeof(Index) * (dim + 1)));
#pragma omp parallel for schedule(static)
      for (Index j = 0; j < nnz; j++) {
        data_[j] = {real[j], imag[j]};
        indptr_[j] = indptr[j];
        indices_[j] = indices[j];
      }
      std::shared_ptr<CsrHdMatrix<T>> csr = std::make_shared<CsrHdMatrix<T>>(dim, nnz, indptr_, indices_, data_);
      out.push_back(Hamiltonian<T>(csr, n_qubits, how_to[i]));
    }
  }
  return out;
}
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDQUANTUM_MS_TRANSLATOR_HAM_TRANSLATOR_H_
