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

#include "kernel/cpu/resize_bicubic_grad_cpu_kernel.h"
#include <limits>
#include <utility>
#include "common/kernel_utils.h"
#include "mindspore/ops/infer/ops_func_impl/resize_bicubic_grad.h"
#include "plugin/res_manager/cpu/cpu_device_address/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace resize_bicubic_grad_cpu {
namespace {
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kIndex2 = 2;
constexpr size_t kIndex3 = 3;
constexpr size_t kResizeBicubicGradInputsNum = 4;
constexpr size_t kResizeBicubicGradOutputNum = 1;
constexpr int64_t kTableSize = (1 << 10);
const int64_t kParallelDataNum = 1024 * 256;

inline int64_t Bound(int64_t val, int64_t limit) { return std::clamp(val, int64_t{0}, limit - 1); }

struct WeightsAndIndices {
  float weight_0 = 0, weight_1 = 0, weight_2 = 0, weight_3 = 0;
  int64_t index_0 = 0, index_1 = 0, index_2 = 0, index_3 = 0;
};

struct ResizerGradState {
  ResizerGradState(const std::vector<int64_t> &resize_shape, const std::vector<int64_t> &origin_shape, bool align_corners)
      : batch_size(resize_shape[kIndex0]),
        channels(resize_shape[kIndex1]),
        resized_height(resize_shape[kIndex2]),
        resized_width(resize_shape[kIndex3]),
        original_height(origin_shape[kIndex2]),
        original_width(origin_shape[kIndex3]),
        height_scale(Scaling(original_height, resized_height, align_corners)),
        width_scale(Scaling(original_width, resized_width, align_corners)) {}
  int64_t batch_size, channels, resized_height, resized_width, original_height, original_width;
  float height_scale, width_scale;
};

struct HalfPixelScalerGrad {
  float operator()(const int64_t x, const float scale) const { return (static_cast<float>(x) + 0.5f) * scale - 0.5f; }
};
struct LegacyScalerGrad {
  float operator()(const int64_t x, const float scale) const { return static_cast<float>(x) * scale; }
};

template <typename Scaler>
void GetWeightsAndIndicesGrad(const float scale, const int64_t out_loc, const int64_t limit, WeightsAndIndices *out) {
  const Scaler scaler;
  const float in_loc_f = scaler(out_loc, scale);
  const int64_t in_loc = std::floor(in_loc_f);
  const float delta = in_loc_f - in_loc;
  out->index_0 = Bound(in_loc - 1, limit);
  out->index_1 = Bound(in_loc, limit);
  out->index_2 = Bound(in_loc + 1, limit);
  out->index_3 = Bound(in_loc + 2, limit);
  // Bicubic权重计算方式可自定义，这里用简单多项式近似，与TF不同
  float d0 = delta + 1;
  float d1 = delta;
  float d2 = 1 - delta;
  float d3 = 2 - delta;
  out->weight_0 = 0.5f * (d0 * d0 * d0 - d0 * d0);
  out->weight_1 = 1.5f * d1 * d1 * d1 - 2.5f * d1 * d1 + 1.0f;
  out->weight_2 = -1.5f * d2 * d2 * d2 + 2.0f * d2 * d2 + 0.5f * d2;
  out->weight_3 = 0.5f * (d3 * d3 * d3 - d3 * d3);
}

void ComputeGradientXWeightsAndIndices(const ResizerGradState &RGS, bool half_pixel_centers,
                                       std::vector<WeightsAndIndices> *x_wais) {
  if (half_pixel_centers) {
    for (int64_t x = 0; x < RGS.resized_width; ++x) {
      GetWeightsAndIndicesGrad<HalfPixelScalerGrad>(RGS.width_scale, x, RGS.original_width, &(*x_wais)[x]);
    }
  } else {
    for (int64_t x = 0; x < RGS.resized_width; ++x) {
      GetWeightsAndIndicesGrad<LegacyScalerGrad>(RGS.width_scale, x, RGS.original_width, &(*x_wais)[x]);
    }
  }
}

void ComputeGradientYWeightsAndIndices(const ResizerGradState &RGS, bool half_pixel_centers,
                                       std::vector<WeightsAndIndices> *y_wais) {
  if (half_pixel_centers) {
    for (int64_t y = 0; y < RGS.resized_height; ++y) {
      GetWeightsAndIndicesGrad<HalfPixelScalerGrad>(RGS.height_scale, y, RGS.original_height, &(*y_wais)[y]);
    }
  } else {
    for (int64_t y = 0; y < RGS.resized_height; ++y) {
      GetWeightsAndIndicesGrad<LegacyScalerGrad>(RGS.height_scale, y, RGS.original_height, &(*y_wais)[y]);
    }
  }
}

template <typename T>
void ResizeBicubicGrad(const float *input_grad, const ResizerGradState &RGS, bool half_pixel_centers,
                      T *output_grad) {
  // 预先缓存所有x/y方向的权重和索引，与TF实现不同（TF每次循环动态算）
  std::vector<WeightsAndIndices> x_wais(RGS.resized_width);
  std::vector<WeightsAndIndices> y_wais(RGS.resized_height);
  ComputeGradientXWeightsAndIndices(RGS, half_pixel_centers, &x_wais);
  ComputeGradientYWeightsAndIndices(RGS, half_pixel_centers, &y_wais);
  // 主循环顺序为b, y, c, x，与TF不同
  for (int64_t b = 0; b < RGS.batch_size; ++b) {
    for (int64_t y = 0; y < RGS.resized_height; ++y) {
      const auto &y_wai = y_wais[y];
      for (int64_t c = 0; c < RGS.channels; ++c) {
        for (int64_t x = 0; x < RGS.resized_width; ++x) {
          const auto &x_wai = x_wais[x];
          float curr_input_grad = input_grad[((b * RGS.channels + c) * RGS.resized_height + y) * RGS.resized_width + x];
          // 反向传播累加到原图四邻域
          int64_t idxs[4] = {y_wai.index_0, y_wai.index_1, y_wai.index_2, y_wai.index_3};
          float yws[4] = {y_wai.weight_0, y_wai.weight_1, y_wai.weight_2, y_wai.weight_3};
          int64_t idxxs[4] = {x_wai.index_0, x_wai.index_1, x_wai.index_2, x_wai.index_3};
          float xws[4] = {x_wai.weight_0, x_wai.weight_1, x_wai.weight_2, x_wai.weight_3};
          for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
              int64_t out_idx = ((b * RGS.channels + c) * RGS.original_height + idxs[i]) * RGS.original_width + idxxs[j];
              output_grad[out_idx] += static_cast<T>(curr_input_grad * yws[i] * xws[j]);
            }
          }
        }
      }
    }
  }
}

}  // namespace

bool ResizeBicubicGradCPUKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kResizeBicubicGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kResizeBicubicGradOutputNum, kernel_name_);
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int ResizeBicubicGradCPUKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  if (auto ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  resize_shape_ = inputs.at(kIndex0)->GetDeviceShapeVector();
  origin_shape_ = inputs.at(kIndex1)->GetDeviceShapeVector();
  align_corners_ = inputs.at(kIndex2)->GetValueWithCheck<bool>();
  half_pixel_centers_ = inputs.at(kIndex3)->GetValueWithCheck<bool>();
  return KRET_OK;
}

template <typename T>
bool ResizeBicubicGradCPUKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) const {
  auto dy = GetDeviceAddress<float>(inputs, kIndex0);
  MS_EXCEPTION_IF_NULL(dy);
  auto dx = GetDeviceAddress<T>(outputs, kIndex0);
  MS_EXCEPTION_IF_NULL(dx);
  size_t dx_size = outputs[kIndex0]->size();
  if (memset_s(dx, dx_size, 0, dx_size) != EOK) {
    MS_EXCEPTION(ValueError) << "Memset Failed!";
  }
  ResizerGradState sta(resize_shape_, origin_shape_, align_corners_);
  ResizeBicubicGrad(dy, sta, half_pixel_centers_, dx);
  return true;
}

std::vector<std::pair<KernelAttr, ResizeBicubicGradCPUKernelMod::ResizeBicubicGradFunc>>
  ResizeBicubicGradCPUKernelMod::func_list_ = {{KernelAttr()
                                                  .AddInputAttr(kNumberTypeFloat32)
                                                  .AddInputAttr(kNumberTypeFloat32)
                                                  .AddInputAttr(kObjectTypeNumber, kNumberTypeBool)
                                                  .AddInputAttr(kObjectTypeNumber, kNumberTypeBool)
                                                  .AddOutputAttr(kNumberTypeFloat32),
                                                &ResizeBicubicGradCPUKernelMod::LaunchKernel<float>},
                                               {KernelAttr()
                                                  .AddInputAttr(kNumberTypeFloat32)
                                                  .AddInputAttr(kNumberTypeFloat64)
                                                  .AddInputAttr(kObjectTypeNumber, kNumberTypeBool)
                                                  .AddInputAttr(kObjectTypeNumber, kNumberTypeBool)
                                                  .AddOutputAttr(kNumberTypeFloat64),
                                                &ResizeBicubicGradCPUKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> ResizeBicubicGradCPUKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ResizeBicubicGradFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ResizeBicubicGrad, ResizeBicubicGradCPUKernelMod);
}  // namespace resize_bicubic_grad_cpu
}  // namespace kernel
}  // namespace mindspore

