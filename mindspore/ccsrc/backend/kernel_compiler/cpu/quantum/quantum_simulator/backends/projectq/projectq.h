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
#ifndef MINDQUANTUM_BACKENDS_PROJECTQ_PROJECTQ_H_
#define MINDQUANTUM_BACKENDS_PROJECTQ_PROJECTQ_H_
#ifndef MQONLY
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/utils.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/gate/base_gate.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/hamiltonian/hamiltonian.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/pr/parameter_resolver.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/backends/projectq/utils.h"
#include "projectq/backends/_sim/_cppkernels/simulator.hpp"
#else
#include "projectq/projectq/backends/_sim/_cppkernels/simulator.hpp"
#include "../../gate/base_gate.h"
#include "../../hamiltonian/hamiltonian.h"
#include "../../pr/parameter_resolver.h"
#include "../../utils.h"
#include "./utils.h"
#endif
namespace mindspore {
namespace kernel {
namespace mindquantum {
namespace projectq {
template <typename T>
class Projectq : public Simulator {
 private:
  unsigned n_qubits_;
  VT<unsigned> ordering_;
  unsigned len_;

 public:
  Projectq() : Simulator(1, 1), n_qubits_(1) {
    for (unsigned i = 0; i < n_qubits_; i++) {
      ordering_.push_back(i);
    }
    len_ = (1UL << (n_qubits_ + 1));
  }

  Projectq(unsigned seed, unsigned N) : Simulator(seed, N), n_qubits_(N) {
    for (unsigned i = 0; i < n_qubits_; i++) {
      ordering_.push_back(i);
    }
    len_ = (1UL << (n_qubits_ + 1));
  }

  void InitializeSimulator() {
    if (vec_ != NULL) {
      free(vec_);
    }
    vec_ = (StateVector)calloc(len_, sizeof(calc_type));
  }

  void InitializeSimulator(const VT<BaseGate<T>> &circ) {
    Projectq::InitializeSimulator();
    Projectq::ApplyCircuit(circ);
  }

  void InitializeSimulator(CTP<T> vec) {}

  void ApplyGate(const BaseGate<T> &gate) {
    Projectq::apply_controlled_gate(MCast<T>(gate.base_matrix_.matrix_), VCast(gate.obj_qubits_),
                                    VCast(gate.ctrl_qubits_));
  }

  void ApplyGate(const BaseGate<T> &gate, const ParameterResolver<T> &pr, bool diff = false) {
    T theta = LinearCombine(pr, gate.params_);
    if (diff) {
      Projectq::apply_controlled_gate(MCast<T>(gate.param_diff_matrix_(theta).matrix_), VCast(gate.obj_qubits_),
                                      VCast(gate.ctrl_qubits_));
    } else {
      Projectq::apply_controlled_gate(MCast<T>(gate.param_matrix_(theta).matrix_), VCast(gate.obj_qubits_),
                                      VCast(gate.ctrl_qubits_));
    }
  }
  void ApplyCircuit(const VT<BaseGate<T>> &circ) {
    for (auto &gate : circ) {
      Projectq::ApplyGate(gate);
    }
    Projectq::run();
  }

  void ApplyCircuit(const VT<BaseGate<T>> &circ, const ParameterResolver<T> &pr) {
    for (auto &gate : circ) {
      if (gate.parameterized_) {
        Projectq::ApplyGate(gate, pr);
      } else {
        Projectq::ApplyGate(gate);
      }
    }
    Projectq::run();
  }

  void ApplyHamiltonian(const Hamiltonian<T> &ham) {
    Projectq::run();
    if (ham.how_to == ORIGIN) {
      Projectq::apply_qubit_operator(HCast<T>(ham.ham_), Projectq::ordering_);
    } else if (ham.how_to == BACKEND) {
      Projectq::vec_ = sparse::Csr_Dot_Vec<T, double>(ham.ham_sparse_main_, Projectq::vec_);
      Projectq::vec_ = sparse::Csr_Dot_Vec<T, double>(ham.ham_sparse_second_, Projectq::vec_);
    } else {
      Projectq::vec_ = sparse::Csr_Dot_Vec<T, double>(ham.ham_sparse_main_, Projectq::vec_);
    }
  }

  void GetExpectation(const Hamiltonian<T> &ham);

  void EvolWithGrad(const Hamiltonian<T> &ham, const VT<BaseGate<T>> &circ, const ParameterResolver<T> &pr);

  void EvolWithGrad(const Hamiltonian<T> &ham, const VT<BaseGate<T>> &circ1, const VT<BaseGate<T>> &circ2,
                    const ParameterResolver<T> &pr);
};
}  // namespace projectq
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDQUANTUM_BACKENDS_PROJECTQ_PROJECTQ_H_
