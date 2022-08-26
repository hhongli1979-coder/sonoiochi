/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/erfinv_cpu_kernel.h"
#include "mindspore/core/ops/erfinv.h"

#include<iostream>
#include <cmath>
#include <limits>

using namespace std;

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kErfinvInputsNum = 1;
constexpr size_t kErfinvOutputsNum = 1;
constexpr float CENTRAL_RANGE = 0.7;
constexpr double PI = 3.14159265358979323846264338327950288;
}  // namespace

bool ErfinvCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Erfinv>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(ERROR) << "cast Erfinv ops failed!";
    return false;
  }
  kernel_name_ = kernel_ptr->name();
  return MatchKernelFunc(base_operator, inputs, outputs);
}

int ErfinvCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs,
                               const std::map<uint32_t, tensor::TensorPtr> &others) {
  int ret = 0;
  if ((ret = NativeCpuKernelMod::Resize(base_operator, inputs, outputs, others)) != 0) {
    MS_LOG(WARNING) << kernel_name_ << " reinit failed.";
    return ret;
  }
  return 0;
}

template <typename T>
bool ErfinvCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &workspace,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kErfinvInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kErfinvOutputsNum, kernel_name_);
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  size_t total = inputs[0]->size / sizeof(T);
  auto task = [&input, &output](size_t start, size_t end) {
    T a[4] = {T(0.886226899), T(-1.645349621), T(0.914624893), T(-0.140543331)};
    T b[4] = {T(-2.118377725), T(1.442710462), T(-0.329097515), T(0.012229801)};
    T c[4] = {T(-1.970840454), T(-1.624906493), T(3.429567803), T(1.641345311)};
    T d[2] = {T(3.543889200), T(1.637067800)};
    for (size_t i = start; i < end; i++) {
      T z, num, dem;
      auto y_abs = T(abs(input[i]));
      if (y_abs > 1.0) {
        output[i] = numeric_limits<T>::quiet_NaN();
      }else if (y_abs == 1.0) {
        output[i] = copysign(numeric_limits<T>::infinity(), y_abs);
      }else {
        if (y_abs <= static_cast<T>(CENTRAL_RANGE)) {
          z = input[i] * input[i];
          num = (((a[3] * z + a[2]) * z + a[1]) * z + a[0]);
          dem = ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + static_cast<T>(1.0));
          output[i] = input[i] * num / dem;

          }else {
            z = sqrt(-log((static_cast<T>(1.0) - y_abs) / static_cast<T>(2.0)));
            num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
            dem = (d[1] * z + d[0]) * z + static_cast<T>(1.0);
            output[i] = copysign(num, input[i]) / dem;
          }
          output[i] =
            output[i] - (erf(output[i]) - input[i]) /
                          ((static_cast<T>(2.0) / static_cast<T>(sqrt(PI))) * exp(-output[i] * output[i]));
          output[i] =
            output[i] - (erf(output[i]) - input[i]) /
                          ((static_cast<T>(2.0) / static_cast<T>(sqrt(PI))) * exp(-output[i] * output[i]));
      }
    }
  };
  ParallelLaunchAutoSearch(task, total, this, &parallel_search_info_);
  return true;
}

const std::vector<std::pair<KernelAttr, ErfinvCpuKernelMod::KernelRunFunc>> &ErfinvCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, ErfinvCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &ErfinvCpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &ErfinvCpuKernelMod::LaunchKernel<double>}};
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Erfinv, ErfinvCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
