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

#ifndef MINDQUANTUM_BASE_GATE_
#define MINDQUANTUM_BASE_GATE_
#ifndef MQONLY
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/utils.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/pr/parameter_resolver.h"
#else
#include "../utils.h"
#include "../pr/parameter_resolver.h"
#endif

#include <string>

namespace mindspore {
namespace mindquantum {
template <typename T>
struct BaseGate {
  bool parameterized_;
  std::string name_;
  VT<Index> obj_qubits_;
  VT<Index> ctrl_qubits_;
  ParameterResolver<T> params_;
  VVT<CT<T>> base_matrix_;
  VVT<CT<T>> (*para_matrix_)(T para);
  VVT<CT<T>> (*para_diff_matrix_)(T para);
};
}  // namespace mindquantum
}  // namespace mindspore
#endif  // MINDQUANTUM_BASE_GATE_
