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
#include "backend/kernel_compiler/cpu/softplus_cpu_kernel.h"
#include <Eigen/Dense>
#include <algorithm>
#include <functional>
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
void SoftplusCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_shapes_.clear();
  input_shapes_.insert(input_shapes_.end(), src_shape.begin(), src_shape.end());
}

bool SoftplusCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                               const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(EXCEPTION) << "Softplus error input output size!";
  }
  MS_EXCEPTION_IF_NULL(inputs[0]);
  MS_EXCEPTION_IF_NULL(outputs[0]);

  int dims = std::accumulate(input_shapes_.begin(), input_shapes_.end(), sizeof(int), std::multiplies<int>());
  if (dims <= 0) {
    MS_LOG(EXCEPTION) << "Invalid input dim size: " << dims;
  }
  float *input = reinterpret_cast<float *>(inputs[0]->addr);
  float *output = reinterpret_cast<float *>(outputs[0]->addr);

  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(output);

  // int row = 1;
  auto input_matrix = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(input, 1, dims);
  auto output_matrix = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(output, 1, dims);
  // cppcheck-suppress redundantInitialization
  // cppcheck-suppress unreadVariable
  output_matrix = (1.0f + input_matrix.array().exp()).log();

  return true;
}
}  // namespace kernel
}  // namespace mindspore
