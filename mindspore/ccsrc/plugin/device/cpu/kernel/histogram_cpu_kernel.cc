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

#include "plugin/device/cpu/kernel/histogram_cpu_kernel.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kInputNum = 1;
const uint32_t kOutputNum = 1;

// whether two float or double numbers are equal. ulp: units in the last place.
template <typename T>
typename std::enable_if<!std::numeric_limits<T>::is_integer, bool>::type is_equal(T x, T y, int ulp = 2) {
  // the machine epsilon has to be scaled to the magnitude of the values used
  // and multiplied by the desired precision in ULPs (units in the last place)
  return std::fabs(x - y) < std::numeric_limits<T>::epsilon() * std::fabs(x + y) * ulp ||
         std::fabs(x - y) < std::numeric_limits<T>::min();
}
}  // namespace

void HistogramCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  x_type = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex0);
  bins = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "bins");
  min_attr = common::AnfAlgo::GetNodeAttr<float>(kernel_node, "min");
  max_attr = common::AnfAlgo::GetNodeAttr<float>(kernel_node, "max");
}

bool HistogramCPUKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                   const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  switch (x_type) {
    case kNumberTypeFloat16: {
      HistogramDoCompute<Eigen::half, double>(inputs, workspace, outputs);
      break;
    }
    case kNumberTypeFloat32: {
      HistogramDoCompute<float, float>(inputs, workspace, outputs);
      break;
    }
    case kNumberTypeInt32: {
      HistogramDoCompute<int32_t, double>(inputs, workspace, outputs);
      break;
    }
    default:
      MS_EXCEPTION(TypeError) << kernel_name_ << " not suppot data type [" << x_type << "].";
      break;
  }
  return true;
}

template <typename T, typename Tc>
void HistogramCPUKernelMod::HistogramDoCompute(const std::vector<AddressPtr> &inputs,
                                               const std::vector<AddressPtr> &workspace,
                                               const std::vector<AddressPtr> &outputs) {
  auto x_data = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  auto y_data = reinterpret_cast<int32_t *>(outputs[kIndex0]->addr);
  size_t x_num = inputs[kIndex0]->size / sizeof(T);
  const int32_t y_num = bins;

  // get the min and max value in tensor x
  auto min_max = std::minmax_element(x_data, x_data + x_num);
  T x_min = *min_max.first;
  T x_max = *min_max.second;
  Tc x_left = static_cast<Tc>(min_attr);
  Tc x_right = static_cast<Tc>(max_attr);
  if (x_min == x_max) {
    x_min -= T(1);
    x_max += T(1);
  }

  // initial y as all zero
  std::fill(y_data, y_data + y_num, 0);

  // special suitation
  if (is_equal(min_attr, max_attr) && is_equal(min_attr, 0.0)) {
    x_left = static_cast<Tc>(x_min);
    x_right = static_cast<Tc>(x_max);
  } else if (max_attr < static_cast<double>(x_min) || min_attr > static_cast<double>(x_max)) {
    return;
  }

  const Tc step = x_right - x_left;
  const int64_t nbins_minus_1 = bins - 1;

  std::mutex hist_mutex;
  auto sharder_histogram = [&](int64_t start, int64_t end) {
    std::vector<int32_t> hist_local(y_num, 0);
    for (int64_t i = start; i < end; ++i) {
      const Tc elt = static_cast<Tc>(x_data[i]);
      if (elt < x_left || elt > x_right) {
        continue;
      }
      int64_t pos =
        static_cast<int64_t>(static_cast<Tc>(elt - x_left) / static_cast<Tc>(step) * (static_cast<Tc>(bins)));
      pos = std::min(pos, nbins_minus_1);
      hist_local[pos] += 1;
    }
    // Locks and updates the common output
    const std::lock_guard<std::mutex> lock(hist_mutex);
    std::transform(hist_local.begin(), hist_local.end(), y_data, y_data, std::plus<int32_t>());
  };
  CPUKernelUtils::ParallelFor(sharder_histogram, x_num);
}
std::vector<KernelAttr> HistogramCPUKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32)};
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Histogram, HistogramCPUKernelMod);
}  // namespace kernel
}  // namespace mindspore
