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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PQC_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PQC_CPU_KERNEL_H_
#include <vector>
#include <memory>
#include <string>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/utils.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/backends/projectq/projectq.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/ms_translator/ham_translator.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/ms_translator/circuit_translator.h"

namespace mindspore {
namespace kernel {
namespace mindquantum {
template <typename T>
class PQCCPUKernel : public CPUKernel {
 private:
  size_t result_len_;
  size_t encoder_g_len_;
  size_t ansatz_g_len_;
  size_t n_samples_;
  size_t n_threads_user_;
  int64_t n_qubits_;
  std::vector<std::string> encoder_params_names_;
  std::vector<std::string> ansatz_params_names_;
  std::vector<Hamiltonian<T>> hams_;
  std::vector<BaseGate<T>> circ_;

 public:
  PQCCPUKernel() = default;
  ~PQCCPUKernel() = default;
  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

  void InitPQCStructure(const CNodePtr &kernel_node);
  void SetThread();
};

MS_REG_CPU_KERNEL_T(PQC,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeFloat32)
                      .AddInputAttr(kNumberTypeFloat32)
                      .AddOutputAttr(kNumberTypeFloat32)
                      .AddOutputAttr(kNumberTypeFloat32)
                      .AddOutputAttr(kNumberTypeFloat32),
                    PQCCPUKernel, float);

MS_REG_CPU_KERNEL_T(PQC,
                    KernelAttr()
                      .AddInputAttr(kNumberTypeFloat64)
                      .AddInputAttr(kNumberTypeFloat64)
                      .AddOutputAttr(kNumberTypeFloat64)
                      .AddOutputAttr(kNumberTypeFloat64)
                      .AddOutputAttr(kNumberTypeFloat64),
                    PQCCPUKernel, double);
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PQC_CPU_KERNEL_H_
