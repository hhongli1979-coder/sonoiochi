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

#ifndef MINDQUANTUM_ENGINE_PQC_SIMULATOR_H_
#define MINDQUANTUM_ENGINE_PQC_SIMULATOR_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "projectq/backends/_sim/_cppkernels/simulator.hpp"
#include "mindquantum/gates/basic_gates.h"
#include "mindquantum/parameter_resolver.h"
#include "mindquantum/circuit.h"
#include "mindquantum/hamiltonian.h"
#include "mindquantum/utils.h"

namespace mindspore {
namespace mindquantum {
class PQCSimulator : public Simulator {
 private:
  Index n_qubits;
  Indexes ordering;
  Index len_;

 public:
  PQCSimulator();
  PQCSimulator(Index seed, Index N);
  void ApplyGate(std::shared_ptr<BasicGate>, const ParameterResolver &, bool);
  void ApplyBlock(const GateBlock &, const ParameterResolver &);
  void ApplyBlocks(const GateBlocks &, const ParameterResolver &);
  void Evolution(const BasicCircuit &, const ParameterResolver &);
  CalcType Measure(Index, Index, bool);
  void ApplyHamiltonian(const Hamiltonian &);
  CalcType GetExpectationValue(const Hamiltonian &);
  std::vector<std::vector<float>> CalcGradient(const BasicCircuit &, const BasicCircuit &,
                                               const std::vector<Hamiltonian> &, const ParameterResolver &,
                                               const std::vector<std::string> &, const std::vector<std::string> &,
                                               bool dummy_circuit_, PQCSimulator &, PQCSimulator &, PQCSimulator &);
  void AllocateAll();
  void DeallocateAll();
  void SetState(const StateVector &);
  std::size_t GetControlMask(Indexes const &);
  void SetZeroState();
};
}  // namespace mindquantum
}  // namespace mindspore
#endif  // MINDQUANTUM_ENGINE_PQC_SIMULATOR_H_
