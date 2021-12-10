/**
 * Copyright 2021 Jilin University
 * Copyright 2020 Huawei Technologies Co., Ltd.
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

#include "backend/kernel_compiler/cpu/betainc_cpu_kernel.h"
#include <functional>
#include <vector>
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace {
const std::uint32_t kBetaincInputNum{3u};
const std::uint32_t kBetaincOutputNum{1u};
// const char *kBetainc{"Betainc"};
const std::int64_t kBetaincParallelNum{64 * 1024};
}  // namespace

namespace mindspore {
namespace kernel {
template <typename T>
void BetaincCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input_types_ = AnfAlgo::GetAllInputDeviceTypes(kernel_node);
  output_type_ = AnfAlgo::GetAllOutputDeviceTypes(kernel_node);
  input0_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input1_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  input2_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
  output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
}

template <typename T>
inline T ScalarBetainc(T a, T b, T x) {
  return Eigen::numext::betainc(a, b, x);
}

template <typename T>
bool BetaincCPUKernel<T>::ComputeBetainc(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  T *input0 = reinterpret_cast<T *>(inputs[0]->addr);
  T *input1 = reinterpret_cast<T *>(inputs[1]->addr);
  T *input2 = reinterpret_cast<T *>(inputs[2]->addr);
  T *output = reinterpret_cast<T *>(outputs[0]->addr);
  std::int64_t total = inputs[0]->size / sizeof(T);
  auto task = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; i++) {
      output[i] = ScalarBetainc(input0[i], input1[i], input2[i]);
    }
  };
  ParallelLaunchAutoSearch(task, total, this, &parallel_search_info_);
  return true;
}

template <typename T>
bool BetaincCPUKernel<T>::CheckBetainc(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &outputs, std::uint32_t inputs_num,
                                       std::uint32_t outputs_num) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), inputs_num, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), outputs_num, kernel_name_);
  MS_EXCEPTION_IF_NULL(inputs[0]);
  MS_EXCEPTION_IF_NULL(inputs[1]);
  MS_EXCEPTION_IF_NULL(inputs[2]);
  if (!IsSameShape(input0_shape_, input1_shape_)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the shape of 'b' should be same with the shape of 'a', "
                      << "but got the shape of 'b': " << Vector2Str(input1_shape_)
                      << " and 'a': " << Vector2Str(input0_shape_);
  }
  if (!IsSameShape(input0_shape_, input2_shape_)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the shape of 'x' should be same with the shape of 'a', "
                      << "but got the shape of 'x': " << Vector2Str(input2_shape_)
                      << " and 'a': " << Vector2Str(input0_shape_);
  }
  if (!IsSameShape(input0_shape_, output_shape_)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the shape of output should be same with the shape of the 'a', "
                      << "but got the shape of the output: " << Vector2Str(output_shape_)
                      << " and 'a': " << Vector2Str(input0_shape_);
  }
  return true;
}

template <typename T>
bool BetaincCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                 const std::vector<kernel::AddressPtr> &workspace,
                                 const std::vector<kernel::AddressPtr> &outputs) {
  if (!CheckBetainc(inputs, outputs, kBetaincInputNum, kBetaincOutputNum)) {
    return false;
  }
  return ComputeBetainc(inputs, outputs);
}
}  // namespace kernel
}  // namespace mindspore