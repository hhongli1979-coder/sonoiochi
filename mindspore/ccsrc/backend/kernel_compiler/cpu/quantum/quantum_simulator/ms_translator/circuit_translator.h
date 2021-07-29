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

#ifndef MINDQUANTUM_MS_TRANSLATOR_CIRCUIT_TRANSLATOR_H_
#define MINDQUANTUM_MS_TRANSLATOR_CIRCUIT_TRANSLATOR_H_
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/utils.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/gate/gates.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/gate/base_gate.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/pr/parameter_resolver.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
namespace mindquantum {
template <typename T>
VT<BaseGate<T>> GetCircuitFromMS(const CNodePtr &kernel_node) {
  auto gate_names = AnfAlgo::GetNodeAttr<VS>(kernel_node, kGateNames);
  auto gate_matrix = AnfAlgo::GetNodeAttr<VT<VVT<VS>>>(kernel_node, kGateMatrix);
  auto gate_obj_qubits = AnfAlgo::GetNodeAttr<VVT<Index>>(kernel_node, kGateObjQubits);
  auto gate_ctrl_qubits = AnfAlgo::GetNodeAttr<VVT<Index>>(kernel_node, kGateCtrlQubits);
  auto gate_thetas = AnfAlgo::GetNodeAttr<VVT<T>>(kernel_node, kGateThetas);
  auto gate_params_names = AnfAlgo::GetNodeAttr<VT<VS>>(kernel_node, kGateParamsNames);
  auto gate_coeff = AnfAlgo::GetNodeAttr<VVT<T>>(kernel_node, kGateCoeff);
  auto gate_requires_grad = AnfAlgo::GetNodeAttr<VVT<bool>>(kernel_node, kGateRequiresGrad);
  VT<BaseGate<T>> circ;
  for (Index i = 0; i < static_cast<Index>(gate_names.size()); i++) {
    if (gate_names[i] == kNPG) {
      BaseGate<T> tmp;
      tmp.name_ = gate_names[i];
      tmp.parameterized_ = false;
      tmp.obj_qubits_ = gate_obj_qubits[i];
      tmp.ctrl_qubits_ = gate_ctrl_qubits[i];
      tmp.base_matrix_ = Dim2MatrixFromRI<T>(gate_matrix[i][0], gate_matrix[i][1]);
    } else {
      auto gate = GetGateByName<T>(gate_names[i]);
      gate.obj_qubits_ = gate_obj_qubits[i];
      gate.ctrl_qubits_ = gate_ctrl_qubits[i];
      if (gate_thetas[i].size()) {
        gate.ApplyValue(gate_thetas[i][0]);
      }
      if (gate.parameterized_) {
        gate.params_ = ParameterResolver<T>(gate_params_names[i], gate_coeff[i], gate_requires_grad[i]);
      }
    }
  }
  return circ;
}
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDQUANTUM_MS_TRANSLATOR_CIRCUIT_TRANSLATOR_H_
