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
#ifndef MINDQUANTUM_MS_TRANSLATOR_PR_TRANSLATOR_H_
#define MINDQUANTUM_MS_TRANSLATOR_PR_TRANSLATOR_H_
#include "backend/kernel_compiler/cpu/quantum/quantum_simulator/pr/parameter_resolver.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
namespace mindquantum {
template <typename T>
VT<std::shared_ptr<ParameterResolver<T>>> GetPRFromMS(T *encoder_data, T *ansatz_data, size_t n_samples,
                                                      const VT<std::string> &params_enc,
                                                      const VT<std::string> &params_ans) {
  auto n_enc = params_enc.size();
  auto n_ans = params_ans.size();
  VT<std::shared_ptr<ParameterResolver<T>>> out;

  for (size_t i = 0; i < n_samples; i++) {
    ParameterResolver<T> pr;
    for (size_t j = 0; j < n_enc; j++) {
      pr.data_[params_enc[j]] = encoder_data[i * n_enc + j];
    }
    for (size_t j = 0; j < n_ans; j++) {
      pr.data_[params_ans[j]] = ansatz_data[j];
    }
    out.push_back(std::make_shared(pr));
  }
  return out;
}
}  // namespace mindquantum
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDQUANTUM_MS_TRANSLATOR_PR_TRANSLATOR_H_
