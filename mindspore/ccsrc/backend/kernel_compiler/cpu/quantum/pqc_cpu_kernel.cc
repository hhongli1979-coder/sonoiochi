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

#include <omp.h>
#include <utility>
#include <thread>
#include <memory>
#include <algorithm>
#include "utils/ms_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
struct ComputeParam {
  float *encoder_data_cp{nullptr};
  float *ansatz_data_cp{nullptr};
  float *output_cp{nullptr};
  float *gradient_encoder_cp{nullptr};
  float *gradient_data_cp{nullptr};
  mindquantum::BasicCircuit *circ_cp;
  mindquantum::BasicCircuit *herm_circ_cp;
  mindquantum::transformer::Hamiltonians *hams_cp;
  mindquantum::transformer::NamesType *encoder_params_names_cp;
  mindquantum::transformer::NamesType *ansatz_params_names_cp;
  std::vector<std::vector<std::shared_ptr<mindquantum::PQCSimulator>>> *tmp_sims_cp;
  bool dummy_circuit_cp{false};
};

void ComputerForwardBackward(const std::shared_ptr<ComputeParam> &input_params, size_t start, size_t end, size_t id) {
  MS_EXCEPTION_IF_NULL(input_params);
  MS_EXCEPTION_IF_NULL(input_params->encoder_data_cp);
  MS_EXCEPTION_IF_NULL(input_params->ansatz_data_cp);
  MS_EXCEPTION_IF_NULL(input_params->output_cp);
  MS_EXCEPTION_IF_NULL(input_params->gradient_encoder_cp);
  MS_EXCEPTION_IF_NULL(input_params->gradient_data_cp);
  auto encoder_data = input_params->encoder_data_cp;
  auto ansatz_data = input_params->ansatz_data_cp;
  auto output = input_params->output_cp;
  auto gradient_encoder = input_params->gradient_encoder_cp;
  auto gradient_data = input_params->gradient_data_cp;
  auto circ = input_params->circ_cp;
  auto herm_circ = input_params->herm_circ_cp;
  auto hams = input_params->hams_cp;
  auto encoder_params_names = input_params->encoder_params_names_cp;
  auto ansatz_params_names = input_params->ansatz_params_names_cp;
  auto tmp_sims = input_params->tmp_sims_cp;
  auto dummy_circuit = input_params->dummy_circuit_cp;
  mindquantum::ParameterResolver pr;
  for (size_t i = 0; i < ansatz_params_names->size(); i++) {
    pr.data[ansatz_params_names->at(i)] = ansatz_data[i];
  }
  for (size_t n = start; n < end; ++n) {
    for (size_t i = 0; i < encoder_params_names->size(); i++) {
      pr.data[encoder_params_names->at(i)] = encoder_data[n * encoder_params_names->size() + i];
    }
    auto sim = tmp_sims->at(id)[3];
    sim->SetZeroState();
    sim->Evolution(*circ, pr);
    auto e0_grad1_grad_2 =
      sim->CalcGradient(*circ, *herm_circ, *hams, pr, *encoder_params_names, *ansatz_params_names, dummy_circuit,
                        *tmp_sims->at(id)[0], *tmp_sims->at(id)[1], *tmp_sims->at(id)[2]);
    auto energy = e0_grad1_grad_2[0];
    auto grad_encoder = e0_grad1_grad_2[1];
    auto grad_data = e0_grad1_grad_2[2];
    for (size_t poi = 0; poi < hams->size(); poi++) {
      output[n * hams->size() + poi] = energy[poi];
    }
    for (size_t poi = 0; poi < encoder_params_names->size() * hams->size(); poi++) {
      gradient_encoder[n * hams->size() * encoder_params_names->size() + poi] = grad_encoder[poi];
    }
    for (size_t poi = 0; poi < ansatz_params_names->size() * hams->size(); poi++) {
      gradient_data[n * hams->size() * ansatz_params_names->size() + poi] = grad_data[poi];
    }
  }
}
}  // namespace

void PQCCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> encoder_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  n_samples_ = static_cast<unsigned>(encoder_shape[0]);
  n_threads_user_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, N_THREADS_);
  n_qubits_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, N_QUBITS_);
  encoder_params_names_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::NamesType>(kernel_node, ENCODER_PARAMS_NAMES_);
  ansatz_params_names_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::NamesType>(kernel_node, ANSATZ_PARAMS_NAMES_);
  gate_names_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::NamesType>(kernel_node, GATE_NAMES_);
  gate_matrix_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::ComplexMatrixsType>(kernel_node, GATE_MATRIX_);
  gate_obj_qubits_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::Indexess>(kernel_node, GATE_OBJ_QUBITS_);
  gate_ctrl_qubits_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::Indexess>(kernel_node, GATE_CTRL_QUBITS_);
  gate_params_names_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::ParasNameType>(kernel_node, GATE_PARAMS_NAMES_);
  gate_coeff_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::CoeffsType>(kernel_node, GATE_COEFF_);
  gate_requires_grad_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::RequiresType>(kernel_node, GATE_REQUIRES_GRAD_);
  hams_pauli_coeff_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::PaulisCoeffsType>(kernel_node, HAMS_PAULI_COEFF_);
  hams_pauli_word_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::PaulisWordsType>(kernel_node, HAMS_PAULI_WORD_);
  hams_pauli_qubit_ = AnfAlgo::GetNodeAttr<mindquantum::transformer::PaulisQubitsType>(kernel_node, HAMS_PAULI_QUBIT_);

  dummy_circuit_ = !std::any_of(gate_requires_grad_.begin(), gate_requires_grad_.end(),
                                [](const mindquantum::transformer::RequireType &rr) {
                                  return std::any_of(rr.begin(), rr.end(), [](const bool &r) { return r; });
                                });

  auto circs = mindquantum::transformer::CircuitTransfor(gate_names_, gate_matrix_, gate_obj_qubits_, gate_ctrl_qubits_,
                                                         gate_params_names_, gate_coeff_, gate_requires_grad_);
  circ_ = circs[0];
  herm_circ_ = circs[1];

  hams_ = mindquantum::transformer::HamiltoniansTransfor(hams_pauli_coeff_, hams_pauli_word_, hams_pauli_qubit_);

  n_threads_user_ = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  if (n_samples_ < n_threads_user_) {
    n_threads_user_ = n_samples_;
  }
  for (size_t i = 0; i < n_threads_user_; i++) {
    tmp_sims_.push_back({});
    for (size_t j = 0; j < 4; j++) {
      auto tmp = std::make_shared<mindquantum::PQCSimulator>(1, n_qubits_);
      tmp_sims_.back().push_back(tmp);
    }
  }
}

bool PQCCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                          const std::vector<kernel::AddressPtr> & /*workspace*/,
                          const std::vector<kernel::AddressPtr> &outputs) {
  auto encoder_data = reinterpret_cast<float *>(inputs[0]->addr);
  auto ansatz_data = reinterpret_cast<float *>(inputs[1]->addr);
  auto output = reinterpret_cast<float *>(outputs[0]->addr);
  auto gradient_encoder = reinterpret_cast<float *>(outputs[1]->addr);
  auto gradient_data = reinterpret_cast<float *>(outputs[2]->addr);
  MS_EXCEPTION_IF_NULL(encoder_data);
  MS_EXCEPTION_IF_NULL(ansatz_data);
  MS_EXCEPTION_IF_NULL(output);
  MS_EXCEPTION_IF_NULL(gradient_encoder);
  MS_EXCEPTION_IF_NULL(gradient_data);

  std::vector<common::Task> tasks;
  std::vector<std::shared_ptr<ComputeParam>> thread_params;
  tasks.reserve(n_threads_user_);

  size_t end = 0;
  size_t offset = n_samples_ / n_threads_user_;
  size_t left = n_samples_ % n_threads_user_;
  for (size_t i = 0; i < n_threads_user_; ++i) {
    auto params = std::make_shared<ComputeParam>();
    params->encoder_data_cp = encoder_data;
    params->ansatz_data_cp = ansatz_data;
    params->output_cp = output;
    params->gradient_encoder_cp = gradient_encoder;
    params->gradient_data_cp = gradient_data;
    params->circ_cp = &circ_;
    params->herm_circ_cp = &herm_circ_;
    params->hams_cp = &hams_;
    params->encoder_params_names_cp = &encoder_params_names_;
    params->ansatz_params_names_cp = &ansatz_params_names_;
    params->tmp_sims_cp = &tmp_sims_;
    params->dummy_circuit_cp = dummy_circuit_;
    size_t start = end;
    end = start + offset;
    if (i < left) {
      end += 1;
    }
    auto task = [&params, start, end, i]() {
      ComputerForwardBackward(params, start, end, i);
      return common::SUCCESS;
    };
    tasks.emplace_back(task);
    thread_params.emplace_back(params);
  }
  common::ThreadPool::GetInstance().SyncRun(tasks);
  return true;
}
}  // namespace kernel
}  // namespace mindspore
