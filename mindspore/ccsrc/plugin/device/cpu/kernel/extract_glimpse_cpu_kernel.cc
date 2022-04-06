/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/cpu/kernel/extract_glimpse_cpu_kernel.h"
#include <string>
#include <random>
#include <iostream>
#include <algorithm>
#include <utility>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

using namespace std;
random_device rd;
mt19937 gen(rd());
uniform_real_distribution<float> dis_uniform(0.0f, 255.0f);
normal_distribution<float> dis_normal(10, 0.5);
namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kExtractGlimpseInputsNum = 3;
constexpr size_t kExtractGlimpseOutputsNum = 1;
}  // namespace
void ExtractGlimpseCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  const size_t kInputIndex2 = 2;
  input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  size_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  offsets_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kInputIndex2);
  output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  centered = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "centered");
  normalized = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "normalized");
  noise = common::AnfAlgo::GetNodeAttr<string>(kernel_node, "noise");
  uniform_noise = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "uniform_noise");
}
bool ExtractGlimpseCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  const size_t kInputIndex3 = 2;
  const size_t kInputIndex4 = 3;
  float *x_data = reinterpret_cast<float *>(inputs[0]->addr);
  int32_t *ss_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  float *offsers_data = reinterpret_cast<float *>(inputs[2]->addr);
  float *y_data = reinterpret_cast<float *>(outputs[0]->addr);
  uint64_t batch_cnt = input_shape[0];
  uint64_t image_height = input_shape[1];
  uint64_t image_width = input_shape[kInputIndex3];
  uint64_t channels = input_shape[kInputIndex4];
  uint64_t g_height = ss_data[0], g_width = ss_data[1];
  uint64_t size1 = image_width * image_height * channels;
  uint64_t size2 = image_width * channels;
  uint64_t size3 = g_height * g_width * channels;
  uint64_t size4 = size3 / g_height;
  uint64_t g_size = g_width * g_height;

  if (batch_cnt < 8 * 1024) {
    for (uint64_t i = 0; i < batch_cnt; i++) {
      float x = offsets_data[i << 1];
      float y = offsets_data[1 + (i << 1)];
      if (normalized) {
        x *= image_height;
        y *= image_width;
      }
      if (centered) {
        x /= 2.0f;
        y /= 2.0f;
        x += image_height / 2.0f;
        y += image_width / 2.0f;
      }
      x -= g_height / 2.0f;
      y -= g_width / 2.0f;

      auto task = [&](int64_t st, int64_t ed) {
        for (int64_t v = st; v < ed; v++) {
          int64_t j = v / g_width, k = v % g_width;
          uint64_t a = static_cast<int64_t>(x) + j, b = static_cast<int64_t>(y) + k;
          uint64_t pos_y = i * size3 + j * size4 + k * channels;
          if (a >= image_height || b >= image_width) {
            for (uint64_t u = 0; u < channels; u++) {
              if (uniform_noise)
                y_data[pos_y + u] = dis_uniform(gen);
              else if (noise == "zero")
                y_data[pos_y + u] = 0.0f;
              else if (noise == "gaussian")
                y_data[pos_y] = max(0.0f, dis_normal(gen));
              else {
                MS_LOG(EXCEPTION) << "noise type unsupported.";
              }
            }
            continue;
          }
          uint64_t pos_x = i * size1 + a * size2 + b * channels;
          for (uint u = 0; u < channels; u++) {
            y_data[pos_y + u] = x_data[pos_x + u];
          }
        }
      };
      if (g_size < 8 * 1024) {
        task(0, g_size);
      } else {
        CPUKernelUtils::ParallelFor(task, g_size);
      }
    }
  } else {
    auto task = [&](size_t st, size_t ed) {
      for (uint64_t i = st; i < ed; i++) {
        float x = offsets_data[i << 1];
        float y = offsets_data[1 + (i << 1)];
        if (normalized) {
          x *= image_height;
          y *= image_width;
        }
        if (centered) {
          x /= 2.0f;
          y /= 2.0f;
          x += image_height / 2.0f;
          y += image_width / 2.0f;
        }
        x -= g_height / 2.0f;
        y -= g_width / 2.0f;
        for (uint64_t v = 0; v < g_size; v++) {
          int64_t j = v / g_width, k = v % g_width;
          uint64_t a = static_cast<int64_t>(x) + j, b = static_cast<int64_t>(y) + k;
          uint64_t pos_y = i * size3 + j * size4 + k * channels;
          if (a >= image_height || b >= image_width) {
            for (uint64_t u = 0; u < channels; u++) {
              if (uniform_noise)
                y_data[pos_y + u] = dis_uniform(gen);
              else if (noise == "zero")
                y_data[pos_y + u] = 0.0f;
              else if (noise == "gaussian")
                y_data[pos_y] = max(0.0f, dis_normal(gen));
              else {
                MS_LOG(EXCEPTION) << "noise type unsupported.";
              }
            }
            continue;
          }
          uint64_t pos_x = i * size1 + a * size2 + b * channels;
          for (uint u = 0; u < channels; u++) {
            y_data[pos_y + u] = x_data[pos_x + u];
          }
        }
      }
    };
    CPUKernelUtils::ParallelFor(task, batch_cnt);
  }
  return true;
}
std::vector<KernelAttr> ExtractGlimpseCpuKernelMod::GetOpsSupport() {
  static std::vector<KernelAttr> support_list = {
  KernelAttr()
    .AddInputAttr(kNumberTypeFloat32)
    .AddInputAttr(kNumberTypeInt32)
    .AddInputAttr(kNumberTypeFloat32)
    .AddOutputAttr(kNumberTypeFloat32)};
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ExtractGlimpse, ExtractGlimpseCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
