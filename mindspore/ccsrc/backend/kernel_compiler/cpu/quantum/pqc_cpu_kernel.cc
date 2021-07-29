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
#include "backend/kernel_compiler/cpu/quantum/pqc_cpu_kernel.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/backends/projectq/projectq.h"
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/gate/gates.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "common/thread_pool.h"
#include <omp.h>

namespace mindspore {
namespace kernel {
namespace mindquantum {
template <typename T>
void PQCCPUKernel<T>::SetThread() {
  MS_LOG(INFO) << "MQ@n_threads_users_ set by user " << n_threads_user_;
  MS_LOG(INFO) << "MQ@System max thread " << common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  n_threads_user_ = std::min(n_threads_user_, common::ThreadPool::GetInstance().GetSyncRunThreadNum());
  if (n_samples_ < n_threads_user_) {
    n_threads_user_ = n_samples_;
  }
  MS_LOG(INFO) << "MQ@real batch parallel threads " << n_threads_user_;
  MS_LOG(INFO) << "MQ@max omp threads " << omp_get_max_threads();
}

template <typename T>
void PQCCPUKernel<T>::InitPQCStructure(const CNodePtr &kernel_node) {
  n_threads_user_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, kNThreads);
  n_qubits_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, kNQubits);
  encoder_params_names_ = AnfAlgo::GetNodeAttr<std::vector<std::string>>(kernel_node, kEncoderParamsNames);
  ansatz_params_names_ = AnfAlgo::GetNodeAttr<std::vector<std::string>>(kernel_node, kAnsatzParamsNames);
  hams_ = GetHamiltonianFromMS<T>(kernel_node);
  circ_ = GetCircuitFromMS<T>(kernel_node);
}

template <typename T>
void PQCCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> encoder_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> ansatz_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  std::vector<size_t> result_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  std::vector<size_t> encoder_g_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);
  std::vector<size_t> ansatz_g_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 2);
  if (encoder_shape.size() != 2 || ansatz_shape.size() != 1 || result_shape.size() != 2 ||
      encoder_g_shape.size() != 3 || ansatz_g_shape.size() != 3) {
    MS_LOG(EXCEPTION) << "pqc invalid input size";
  }
  result_len_ = result_shape[0] * result_shape[1];
  encoder_g_len_ = encoder_g_shape[0] * encoder_g_shape[1] * encoder_g_shape[2];
  ansatz_g_len_ = ansatz_g_shape[0] * ansatz_g_shape[1] * ansatz_g_shape[2];
  n_samples_ = static_cast<unsigned>(encoder_shape[0]);
  PQCCPUKernel<T>::InitPQCStructure(kernel_node);
  PQCCPUKernel<T>::SetThread();

}

template <typename T>
bool PQCCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspace*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.size() != 2 || outputs.size() != 3) {
    MS_LOG(EXCEPTION) << "pqc error input output size!";
  }
  auto encoder_data = reinterpret_cast<float *>(inputs[0]->addr);
  auto ansatz_data = reinterpret_cast<float *>(inputs[1]->addr);
  auto output = reinterpret_cast<float *>(outputs[0]->addr);
  auto gradient_encoder = reinterpret_cast<float *>(outputs[1]->addr);
  auto gradient_ansatz = reinterpret_cast<float *>(outputs[2]->addr);
  MS_EXCEPTION_IF_NULL(encoder_data);
  MS_EXCEPTION_IF_NULL(ansatz_data);
  MS_EXCEPTION_IF_NULL(output);
  MS_EXCEPTION_IF_NULL(gradient_encoder);
  MS_EXCEPTION_IF_NULL(gradient_ansatz);
  return true;
}
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore
