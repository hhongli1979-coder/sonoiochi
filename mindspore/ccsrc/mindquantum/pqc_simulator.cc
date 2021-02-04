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
#include "mindquantum/pqc_simulator.h"

#include <omp.h>
#include <numeric>

namespace mindspore {
namespace mindquantum {
PQCSimulator::PQCSimulator() : Simulator(1), n_qubits(1) {
  PQCSimulator::AllocateAll();
  for (Index i = 0; i < n_qubits; i++) {
    ordering.push_back(i);
  }
  len_ = (1UL << n_qubits);
}

PQCSimulator::PQCSimulator(Index seed = 1, Index N = 1) : Simulator(seed), n_qubits(N) {
  PQCSimulator::AllocateAll();
  for (Index i = 0; i < n_qubits; i++) {
    ordering.push_back(i);
  }
  len_ = (1UL << n_qubits);
}

void PQCSimulator::ApplyGate(std::shared_ptr<BasicGate> g, const ParameterResolver &paras, bool diff) {
  if (g->is_parameter) {
    if (diff) {
      PQCSimulator::apply_controlled_gate(g->GetDiffMatrix(paras), g->obj_qubits, g->ctrl_qubits);
    } else {
      PQCSimulator::apply_controlled_gate(g->GetMatrix(paras), g->obj_qubits, g->ctrl_qubits);
    }
  } else {
    PQCSimulator::apply_controlled_gate(g->GetBaseMatrix(), g->obj_qubits, g->ctrl_qubits);
  }
}

void PQCSimulator::ApplyBlock(const GateBlock &b, const mindquantum::ParameterResolver &paras) {
  for (auto &g : b) {
    PQCSimulator::ApplyGate(g, paras, false);
  }
  PQCSimulator::run();
}

void PQCSimulator::ApplyBlocks(const GateBlocks &bs, const ParameterResolver &paras) {
  for (auto &b : bs) {
    PQCSimulator::ApplyBlock(b, paras);
  }
}

void PQCSimulator::Evolution(BasicCircuit const &circuit, ParameterResolver const &paras) {
  PQCSimulator::ApplyBlocks(circuit.gate_blocks, paras);
}

CalcType PQCSimulator::Measure(Index mask1, Index mask2, bool apply) {
  CalcType out = 0;
#pragma omp parallel for reduction(+ : out) schedule(static)
  for (unsigned i = 0; i < (1UL << n_qubits); i++) {
    if (((i & mask1) == mask1) && ((i | mask2) == mask2)) {
      out = out + std::real(vec_[i]) * std::real(vec_[i]) + std::imag(vec_[i]) * std::imag(vec_[i]);
    } else {
      if (apply) {
        vec_[i] = 0;
      }
    }
  }
  return out;
}

std::vector<std::vector<float>> PQCSimulator::CalcGradient(
  const BasicCircuit &circuit, const BasicCircuit &circuit_hermitian, const std::vector<Hamiltonian> &hamiltonians,
  const ParameterResolver &paras, const std::vector<std::string> &encoder_params_names,
  const std::vector<std::string> &ansatz_params_names, bool dummy_circuit_, PQCSimulator &s_left, PQCSimulator &s_right,
  PQCSimulator &s_right_tmp) {
  // Suppose the simulator already evaluate the circuit.
  std::map<std::string, size_t> poi;
  for (size_t i = 0; i < encoder_params_names.size(); i++) poi[encoder_params_names[i]] = i;
  for (size_t i = 0; i < ansatz_params_names.size(); i++) poi[ansatz_params_names[i]] = i + encoder_params_names.size();
  unsigned len = circuit.gate_blocks[0].size();
  std::vector<float> grad(hamiltonians.size() * poi.size(), 0);
  std::vector<float> e0(hamiltonians.size(), 0);
  // for (auto &it : paras.requires_grad_parameters) {
  //     grad[it] = 0;
  // }

  // #pragma omp parallel for
  for (size_t h_index = 0; h_index < hamiltonians.size(); h_index++) {
    auto &hamiltonian = hamiltonians[h_index];
    s_right.set_wavefunction(vec_, ordering);
    s_left.set_wavefunction(s_right.vec_, ordering);
    s_left.apply_qubit_operator(hamiltonian.ctd, ordering);
    e0[h_index] = static_cast<float>(ComplexInnerProduct(vec_, s_left.vec_, len_).real());
    if (dummy_circuit_) continue;
    // if (!hamiltonian._sparsed) {
    // }else{
    //     e0 = s_left.ApplyHamiltonian(100, hamiltonian);
    // }
    for (unsigned i = 0; i < len; i++) {
      if ((!circuit_hermitian.gate_blocks[0][i]->is_parameter) ||
          (circuit_hermitian.gate_blocks[0][i]->paras.requires_grad_parameters.size() == 0)) {
        s_left.ApplyGate(circuit_hermitian.gate_blocks[0][i], paras, false);
        s_right.ApplyGate(circuit_hermitian.gate_blocks[0][i], paras, false);
      } else {
        s_right.ApplyGate(circuit_hermitian.gate_blocks[0][i], paras, false);
        s_right.run();
        s_right_tmp.set_wavefunction(s_right.vec_, ordering);
        s_right_tmp.ApplyGate(circuit.gate_blocks[0][len - 1 - i], paras, true);
        s_right_tmp.run();
        s_left.run();
        ComplexType gi = 0;
        if (circuit_hermitian.gate_blocks[0][i]->ctrl_qubits.size() == 0) {
          gi = ComplexInnerProduct(s_left.vec_, s_right_tmp.vec_, len_);
        } else {
          gi = ComplexInnerProductWithControl(s_left.vec_, s_right_tmp.vec_, len_,
                                              GetControlMask(circuit_hermitian.gate_blocks[0][i]->ctrl_qubits));
        }
        for (auto &it : circuit_hermitian.gate_blocks[0][i]->paras.requires_grad_parameters) {
          grad[h_index * poi.size() + poi[it]] -=
            static_cast<float>(2 * circuit_hermitian.gate_blocks[0][i]->paras.data[it] * std::real(gi));
        }
        s_left.ApplyGate(circuit_hermitian.gate_blocks[0][i], paras, false);
      }
    }
  }
  std::vector<float> grad1;
  std::vector<float> grad2;
  for (size_t i = 0; i < hamiltonians.size(); i++) {
    for (size_t j = 0; j < poi.size(); j++) {
      if (j < encoder_params_names.size()) {
        grad1.push_back(grad[i * poi.size() + j]);
      } else {
        grad2.push_back(grad[i * poi.size() + j]);
      }
    }
  }
  return {e0, grad1, grad2};
}

void PQCSimulator::AllocateAll() {
  for (unsigned i = 0; i < n_qubits; i++) {
    Simulator::allocate_qubit(i);
  }
}
void PQCSimulator::DeallocateAll() {
  for (unsigned i = 0; i < n_qubits; i++) {
    Simulator::deallocate_qubit(i);
  }
}
void PQCSimulator::SetState(const StateVector &wavefunction) { Simulator::set_wavefunction(wavefunction, ordering); }

std::size_t PQCSimulator::GetControlMask(Indexes const &ctrls) {
  std::size_t ctrlmask =
    std::accumulate(ctrls.begin(), ctrls.end(), 0, [&](Index a, Index b) { return a | (1UL << ordering[b]); });
  return ctrlmask;
}

void PQCSimulator::ApplyHamiltonian(const Hamiltonian &ham) { Simulator::apply_qubit_operator(ham.ctd, ordering); }

CalcType PQCSimulator::GetExpectationValue(const Hamiltonian &ham) {
  return Simulator::get_expectation_value(ham.td, ordering);
}
void PQCSimulator::SetZeroState() {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < len_; i++) {
    vec_[i] = {0, 0};
  }
  vec_[0] = {1, 0};
}
}  // namespace mindquantum
}  // namespace mindspore
