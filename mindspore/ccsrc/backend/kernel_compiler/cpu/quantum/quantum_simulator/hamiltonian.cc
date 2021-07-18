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
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/hamiltonian.h"

#include <utility>
namespace mindspore {
namespace mindquantum {
Hamiltonian::Hamiltonian() {}
Hamiltonian::Hamiltonian(const sparse::GoodHamilt &ham, Index n) : ham_(ham), n_qubits_(n) {}

void Hamiltonian::TransHamiltonianPhaseOne() {
  MS_LOG(INFO) << "The hamiltonian will be sparsed has " << ham_.size() << " pauli strings";
  // sparse::DequeSparseHam ham_sparse;
  ham_sparse_.clear();
  ham_sparse_.resize(ham_.size());
  int step = 0;
#pragma omp parallel for schedule(static)
  for (Index i = 0; i < ham_.size(); i++) {
    auto &gt = ham_.at(i);
    if (gt.second[0].first.size() == 0) {
      ham_sparse_[i] = sparse::IdentitySparse(n_qubits_) * gt.first.first * gt.second[0].second;
    } else {
      ham_sparse_[i] = sparse::GoodTerm2Sparse(gt, n_qubits_);
    }
    if ((++step) % 20 == 0) std::cout << "\r" << step << "\t/" << ham_.size() << "\tfinshed" << std::flush;
  }
  std::cout << "\ncalculate hamiltonian phase1 finished\n";
}

void Hamiltonian::TransHamiltonianPhaseTwo() {
  int n_split = 1;
  int n = ham_sparse_.size();
  // for (size_t i = 1; i < n; ++i) {
  //   ham_sparse_[0] += ham_sparse_[i];
  //   if (i % 20 == 0) {
  //     std::cout << "adding sparse matrix:" << i << "/" << n << std::endl;
  //   }
  // }
  while (n > 1) {
    int half = n / 2 + n % 2;
    std::cout << "n: " << n << "\t, half: " << half << "\n";
    if (n < n_split) {
      break;
    }
#pragma omp parallel for schedule(static) num_threads(half)
    for (int i = half; i < n; i++) {
      ham_sparse_[i - half] += ham_sparse_[i];
      ham_sparse_[i].resize(0, 0);
      ham_sparse_[i].data().squeeze();
    }
    int tmp;
    std::cout << "enter to erase";
    std::cin >> tmp;
    ham_sparse_.erase(ham_sparse_.end() - half + n % 2, ham_sparse_.end());
    std::cout << "erase finished. enter to continue";
    std::cin >> tmp;
    n = half;
  }
  std::cout << "total: " << ham_sparse_.size() << " \nphase2 finished\n";
}

void Hamiltonian::SparseHamiltonian() {
  MS_LOG(INFO) << "sparsing hamiltonian";
  MS_LOG(INFO) << "hamiltonian qubits " << n_qubits_;
  Hamiltonian::TransHamiltonianPhaseOne();
  Hamiltonian::TransHamiltonianPhaseTwo();
  std::swap(matrix_, ham_sparse_[0]);
}

void Hamiltonian::SetTermsDict(Simulator::TermsDict const &d) {
  td_ = d;
  Simulator::ComplexTermsDict().swap(ctd_);
  for (auto &term : td_) {
    ComplexType coeff = {term.second, 0};
    ctd_.push_back(std::make_pair(term.first, coeff));
  }
}

void Hamiltonian::Sparsed(bool s) { ham_sparsed_ = s; }
void Hamiltonian::SetNQubits(Index n) { n_qubits_ = n; }
const bool Hamiltonian::IsSparsed() const { return ham_sparsed_; }
void Hamiltonian::GenerateGoodHamilt() {
  ham_.clear();
  ham_.resize(td_.size());
  int id = 0;
  for (auto &t : td_) {
    auto coeff = t.second;
    int s = 1;
    if (coeff < 0) {
      s = -1;
    }
    auto &term = t.first;
    std::vector<sparse::PauliTerm> pt;
    pt.push_back(std::make_pair(term, s));
    auto pair = FindMinMax(term);
    sparse::GoodTerm gt = std::make_pair(std::make_pair(std::abs(coeff), pair), pt);
    ham_[id] = gt;
    id += 1;
  }
}
const Simulator::ComplexTermsDict &Hamiltonian::GetCTD() const { return ctd_; }
const Simulator::TermsDict &Hamiltonian::GetTD() const { return td_; }
const sparse::DequeSparseHam &Hamiltonian::GetSparsedHam() const { return ham_sparse_; }
const sparse::SparseMatrix &Hamiltonian::GetSparsedMatrix() const { return matrix_; }
void Hamiltonian::SetSparseMatrix(const std::vector<float> &data, const std::vector<int64_t> &row,
                                  const std::vector<int64_t> &col, int64_t n_qubits) {
  MS_LOG(INFO) << "MQ@SetSparseMatrix begin...";
  n_qubits_ = n_qubits;
  matrix_ = sparse::SparseMatrix(1UL << n_qubits, 1UL << n_qubits);
  if (row.size() != col.size() || data.size() / 2 != row.size() || data.size() / 2 != row.size()) {
    MS_LOG(EXCEPTION) << "size of sparse data and row and col not match!";
  }
  // #pragma omp parallel for schedule(static)
  for (Index i = 0; i < row.size(); i++) {
    matrix_.insert(row[i], col[i]) = {data[2 * i], data[2 * i + 1]};
    if (col[i] != row[i]) {
      matrix_.insert(col[i], row[i]) = {data[2 * i], -data[2 * i + 1]};
    }
  }
  matrix_.makeCompressed();
  MS_LOG(INFO) << "MQ@SetSparseMatrix end.";
}
}  // namespace mindquantum
}  // namespace mindspore
