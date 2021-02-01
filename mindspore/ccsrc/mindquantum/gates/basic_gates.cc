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
#include "mindquantum/gates/basic_gates.h"

#include <string>

namespace mindspore {
namespace mindquantum {
BasicGate::BasicGate(const std::string &name, bool is_parameter, const Indexes &obj_qubits, const Indexes &ctrl_qubits,
                     const ParameterResolver &paras)
    : name(name), is_parameter(is_parameter), obj_qubits(obj_qubits), ctrl_qubits(ctrl_qubits), paras(paras) {}

Matrix BasicGate::GetMatrix(const ParameterResolver &paras_out) {
  Matrix m_tmp;
  return m_tmp;
}

Matrix BasicGate::GetDiffMatrix(const ParameterResolver &paras_out) {
  Matrix m_tmp;
  return m_tmp;
}

Matrix &BasicGate::GetBaseMatrix() { return m_base; }
}  // namespace mindquantum
}  // namespace mindspore
