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
#include "plugin/device/cpu/kernel/resize_grad_v2_cpu_kernel.h"
#include <algorithm>
#include <functional>
#include <unordered_map>
#include "mindspore/core/ops/grad/resize_grad_v2.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kResizeGradV2InputsNum = 4;
constexpr size_t kResizeGradV2OutputNum = 1;
constexpr size_t kResizeGradV2InputsDoutShapeSize = 4;
constexpr size_t kResizeGradV2InputsXShapeSize = 4;
}  // namespace

template <typename T>
static inline T AreaPixelComputeSourceIndex(T scale, size_t dst_index,
                                            bool align_corners,
                                            bool cubic) {
  if (align_corners) {
    return scale * static_cast<T>(dst_index);
  } else {
    T src_idx = static_cast<T>(static_cast<double>(scale) *
                (static_cast<double>(dst_index) + 0.5) - 0.5);
    return (!cubic && src_idx < T(0)) ? T(0) : src_idx;
  }
}

template <typename T>
static inline void ComputeSourceIndexAndLambda(size_t in_index[2],
                                               T lambda_data[2], T ratio,
                                               std::vector<size_t> io_data,
                                               bool align_corners) {
  size_t output_index = io_data[0];
  size_t input_size = io_data[1];
  size_t output_size = io_data[2];
  if (output_size == input_size) {
    in_index[0] = output_index;
    in_index[1] = output_index;
    lambda_data[0] = static_cast<T>(1);
    lambda_data[1] = static_cast<T>(0);
  } else {
    const T real_input_index = AreaPixelComputeSourceIndex<T>(
        ratio, output_index, align_corners, false);
    in_index[0] = static_cast<size_t>(real_input_index);
    size_t offset = (in_index[0] < input_size - 1) ? 1 : 0;
    in_index[1] = in_index[0] + offset;
    lambda_data[1] = real_input_index - static_cast<T>(in_index[0]);
    lambda_data[0] = static_cast<T>(1.0) - lambda_data[1];
  }
}

template <typename T>
static inline T ComputeScalesValue(double scale, size_t input_size,
                                     size_t output_size) {
  if (scale > 0.0) {
    if (scale == 0) {
      MS_LOG(ERROR) << "scale could not be 0.";
    }
    return static_cast<T>(1.0 / scale);
  }
  if (output_size == 0) {
    MS_LOG(ERROR) << "output_size could not be 0.";
  }
  return (static_cast<T>(input_size) / output_size);
}

template <typename T>
static inline T AreaPixelComputeScale(size_t input_size,
                                         size_t output_size,
                                         bool align_corners, double scale) {
  if (align_corners) {
    if (output_size > 1) {
      return static_cast<T>(input_size - 1) / (output_size - 1);
    } else {
      return static_cast<T>(0);
    }
  } else {
    return ComputeScalesValue<T>(scale, input_size, output_size);
  }
}

static inline size_t ComputeSourceIndexByNearest(
    const float scale, size_t dst_index, size_t input_size,
    const std::string &nearest_mode_t) {
  if (nearest_mode_t == "round_prefer_ceil") {
    const size_t src_index = std::min(
        static_cast<size_t>(floorf(dst_index * scale + 0.5)), input_size - 1);
    return src_index;
  } else if (nearest_mode_t == "ceil") {
    const size_t src_index = std::min(
        static_cast<size_t>(ceilf(dst_index * scale)), input_size - 1);
    return src_index;
  } else if (nearest_mode_t == "floor") {
    const size_t src_index = std::min(
        static_cast<size_t>(floorf(dst_index * scale)), input_size - 1);
    return src_index;
  }
  const size_t src_index = std::min(
      static_cast<size_t>(ceilf(dst_index * scale - 0.5)), input_size - 1);
  return src_index;
}

static inline size_t NearestIdx(size_t output_index, size_t input_size,
                                  size_t output_size, double scales,
                                  const std::string &nearest_mode_t) {
  if (output_size == input_size) {
    return output_index;
  } else if (output_size == 2 * input_size) {
    return output_index >> 1;
  } else {
    float scale = ComputeScalesValue<float>(scales, input_size, output_size);
    return ComputeSourceIndexByNearest(scale, output_index,
                                                 input_size, nearest_mode_t);
  }
}

template <typename T>
static inline T CubicConvolutionOne(T x, T A) {
  return ((A + static_cast<T>(2)) * x - 
          (A + static_cast<T>(3))) * x * x + static_cast<T>(1);
}

template <typename T>
static inline T CubicConvolutionTwo(T x, T A) {
  return ((A * x - static_cast<T>(5) * A) * x +
          static_cast<T>(8) * A) * x - static_cast<T>(4) * A;
}

template <typename T>
static inline void GetCubicCoefficients(T coeffs[4], T t,
                                                   float cubic_coeff_t) {
  T A = static_cast<T>(cubic_coeff_t);

  T x1 = t;
  coeffs[0] = CubicConvolutionTwo<T>(x1 + static_cast<T>(1.0), A);
  coeffs[1] = CubicConvolutionOne<T>(x1, A);

  T x2 = static_cast<T>(1.0) - t;
  coeffs[2] = CubicConvolutionOne<T>(x2, A);
  coeffs[3] = CubicConvolutionTwo<T>(x2 + static_cast<T>(1.0), A);
}

// data_temp include width, height, x, y
template <typename T>
static void UpsampleIncrementValueBounded(T *data,
                                             std::vector<int64_t> data_temp,
                                             T value) {
  int64_t width = data_temp[0];
  int64_t height = data_temp[1];
  int64_t x = data_temp[2];
  int64_t y = data_temp[3];
  int64_t access_x = std::max(std::min(x, width - 1), static_cast<int64_t>(0));
  int64_t access_y = std::max(std::min(y, height - 1), static_cast<int64_t>(0));
  data[access_y * width + access_x] += value;
}

bool ResizeGradV2CpuKernelMod::Init(const BaseOperatorPtr &base_operator, 
                               const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::ResizeGradV2>(base_operator);
  MS_ERROR_IF_NULL_W_RET_VAL(kernel_ptr, false);

  kernel_name_ = kernel_ptr->name();
  if (outputs.size() != kResizeGradV2OutputNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', output size must be "
                  << kResizeGradV2OutputNum << ", but got " << outputs.size();
    return false;
  }

  std::string coordinate_transformation_mode = kernel_ptr->get_coordinate_transformation_mode();
  if (coordinate_transformation_mode == "align_corners") align_corners_ = true;
  mode_ = kernel_ptr->get_mode();
  if (mode_ != "nearest" && mode_ != "linear" && mode_ != "cubic") {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', mode: " << mode_
                  << " not support now.";
    return false;
  }
  nearest_mode_ = kernel_ptr->get_nearest_mode();
  cubic_coeff_a_ = kernel_ptr->get_cubic_coeff_a();
  if (cubic_coeff_a_ != -0.5 && cubic_coeff_a_ != -0.75) {
    MS_LOG(ERROR) << "For '" << kernel_name_ 
                  << "', cubic_coeff_a can only be -0.5 or -0.75.";
    return false;
  }

  TypeId input_dtype = inputs[0]->GetDtype();
  if (mode_ != "nearest") {
    if (input_dtype != kNumberTypeFloat16 && input_dtype != kNumberTypeFloat32 &&
        input_dtype != kNumberTypeFloat64) {
      MS_LOG(ERROR) << "For '" << kernel_name_ 
                    << "' linear and cubic mode only support float16, float32, float64.";
      return false;
    }
  }

  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  return true;
}

int ResizeGradV2CpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                           const std::vector<KernelTensorPtr> &inputs,
                                           const std::vector<KernelTensorPtr> &outputs,
                                           const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = 0;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost)) != 0) {
    return ret;
  }

  std::vector<int64_t> grad_shape = inputs[kIndex0]->GetShapeVector();
  batch_ = LongToSize(grad_shape[kIndex0]);
  channel_ = LongToSize(grad_shape[kIndex1]);
  in_height_ = LongToSize(grad_shape[kIndex2]);
  in_width_ = LongToSize(grad_shape[kIndex3]);

  return KRET_OK;
}  

template <typename T>
bool ResizeGradV2CpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &workspaces,
                                            const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kResizeGradV2OutputNum, kernel_name_);
  T *input_addr = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[kIndex0]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(input_addr, false);
  MS_ERROR_IF_NULL_W_RET_VAL(output_addr, false);
  auto original_size = inputs[kIndex3];
  size_t *original_size_data = reinterpret_cast<size_t *>(original_size->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(original_size_data, false);
  out_height_ = LongToSize(original_size_data[kIndex2]);
  out_width_ = LongToSize(original_size_data[kIndex3]);
  channels_ = batch_ * channel_;
  out_hw_size_ = out_height_ * out_width_;
  in_hw_size_ = in_height_ * in_width_;

  if (out_height_ == in_height_ && out_width_ == in_width_) {
    for (size_t i = 0; i < channels_ * in_hw_size_; ++i) {
      output_addr[i] = static_cast<T>(input_addr[i]);
    }
    return true;
  }
  if (mode_ == "nearest") {
    align_corners_ = false;
  }

  bool result = false;
  if (mode_ == "nearest") {
    result = LaunchKernelByNearest<T>(inputs, outputs);
  } else if (mode_ == "linear") {
    result = LaunchKernelByLinear<T>(inputs, outputs);
  } else {
    result = LaunchKernelByCubic<T>(inputs, outputs);
  }

  return result;
}

template <typename T>
bool ResizeGradV2CpuKernelMod::LaunchKernelByNearest(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<kernel::AddressPtr> &outputs) {
  T *input_addr = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[kIndex0]->addr);

  if (memset_s(output_addr, outputs[kIndex0]->size, 0, outputs[kIndex0]->size) != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', output buffer memset failed.";
  }

  auto task = [input_addr, output_addr, this](size_t start, size_t end) {
    for (size_t c = start; c < end; c++) {
      for (size_t iw = 0; iw < in_width_; iw++) {
        size_t ow =
            NearestIdx(iw, out_width_, in_width_, scale_w_, nearest_mode_);
        size_t output_offset = c * out_hw_size_ + ow;
        size_t input_offset = c * in_hw_size_ + iw;
        output_addr[output_offset] += input_addr[input_offset];
      }
    }
  };
  ParallelLaunchAutoSearch(task, channels_, this, &parallel_search_info_, pool_);
  return true;
}

template <typename T>
bool ResizeGradV2CpuKernelMod::LaunchKernelByLinear(const std::vector<kernel::AddressPtr> &inputs,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  T *input_addr = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[kIndex0]->addr);

  if (memset_s(output_addr, outputs[kIndex0]->size, 0, outputs[kIndex0]->size) != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', output buffer memset failed.";
  }

  auto task = [input_addr, output_addr, this](size_t start, size_t end) {
    const T width_scale = AreaPixelComputeScale<T>(out_width_, in_width_,
                                                      align_corners_, scale_w_);
    size_t iw0, iw1;
    T w0lambda, w1lambda;
    size_t in_index[2];
    T lambda_data[2];
    for (size_t c = start; c < end; c++) {
      for (size_t ow = 0; ow < in_width_; ow++) {
        std::vector<size_t> io_data = {ow, out_width_, in_width_};
        ComputeSourceIndexAndLambda(in_index, lambda_data, width_scale,
                                        io_data, align_corners_);
        iw0 = in_index[0];
        iw1 = in_index[1];
        w0lambda = lambda_data[0];
        w1lambda = lambda_data[1];
        T grad_input_value = input_addr[c * in_hw_size_ + ow];
        output_addr[c * out_width_ + iw0] += w0lambda * grad_input_value;
        output_addr[c * out_width_ + iw1] += w1lambda * grad_input_value;
      }
    }
  };
  ParallelLaunchAutoSearch(task, channels_, this, &parallel_search_info_, pool_);
  return true;
}

template <typename T>
static void BicubicGeneralComputeHelper(T *in, T *out,
                                           std::vector<size_t> xyhw_data,
                                           float cubic_coeff_a,
                                           std::vector<T> t_xy_data,
                                           std::vector<int64_t> out_xy_data) {
  T x_coeffs[4];
  T y_coeffs[4];

  size_t channels = xyhw_data[0];
  size_t in_width = xyhw_data[1];
  size_t out_width = xyhw_data[2];
  size_t in_height = xyhw_data[3];
  size_t out_height = xyhw_data[4];
  size_t input_x = xyhw_data[5];
  size_t input_y = xyhw_data[6];
  int64_t output_x = out_xy_data[0];
  int64_t output_y = out_xy_data[1];

  GetCubicCoefficients<T>(x_coeffs, t_xy_data[0], cubic_coeff_a);
  GetCubicCoefficients<T>(y_coeffs, t_xy_data[1], cubic_coeff_a);

  for (size_t c = 0; c < channels; c++) {
    (void)c;
    T in_value = in[input_y * in_width + input_x];
    for (int64_t i = 0; i < 4; i++) {
      for (int64_t j = 0; j < 4; j++) {
        std::vector<int64_t> data_temp = {static_cast<int64_t>(out_width), static_cast<int64_t>(out_height),
                                          output_x - 1 + i, output_y - 1 + j};
        UpsampleIncrementValueBounded<T>(
            out, data_temp, in_value * y_coeffs[j] * x_coeffs[i]);
      }
    }
    in += in_width * in_height;
    out += out_width * out_height;
  }
}

template <typename T>
bool ResizeGradV2CpuKernelMod::LaunchKernelByCubic(const std::vector<kernel::AddressPtr> &inputs,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  T *input_addr = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[kIndex0]->addr);

  if (memset_s(output_addr, outputs[kIndex0]->size, 0, outputs[kIndex0]->size) != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', output buffer memset failed.";
  }

  const T height_scale = AreaPixelComputeScale<T>(out_height_, in_height_,
                                                     align_corners_, scale_h_);
  const T width_scale = AreaPixelComputeScale<T>(out_width_, in_width_,
                                                    align_corners_, scale_w_);

  for (size_t input_y = 0; input_y < in_height_; input_y++) {
    for (size_t input_x = 0; input_x < in_width_; input_x++) {
      T *in = input_addr;
      T *out = output_addr;

      const T real_x = AreaPixelComputeSourceIndex(width_scale, input_x,
                                                       align_corners_, true);
      int64_t output_x =
          static_cast<int64_t>(floorf(static_cast<float>(real_x)));
      T t_x = real_x - static_cast<T>(output_x);

      const T real_y = AreaPixelComputeSourceIndex(height_scale, input_y,
                                                       align_corners_, true);
      int64_t output_y =
          static_cast<int64_t>(floorf(static_cast<float>(real_y)));
      T t_y = real_y - static_cast<T>(output_y);

      std::vector<size_t> xyhw_data = {channels_, in_width_, out_width_,
                                       in_height_, out_height_, input_x, input_y};

      std::vector<int64_t> out_xy_data = {output_x, output_y};

      std::vector<T> t_xy_data = {t_x, t_y};

      BicubicGeneralComputeHelper(in, out, xyhw_data, cubic_coeff_a_,
                                     t_xy_data, out_xy_data);
    }
  }
  return true;
}

#define RESIZE_GRAD_V2_CPU_REG(MS_T, T)                                                               \
  KernelAttr().AddInputAttr(MS_T).AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).  \
  AddInputAttr(kNumberTypeInt64).AddOutputAttr(MS_T),                                                 \
    &ResizeGradV2CpuKernelMod::LaunchKernel<T>

const std::vector<std::pair<KernelAttr, ResizeGradV2CpuKernelMod::KernelRunFunc>>
  &ResizeGradV2CpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, ResizeGradV2CpuKernelMod::KernelRunFunc>> func_list = {
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeFloat16, float16)}, 
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeFloat32, float)},
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeFloat64, double)},
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeInt8, int8_t)},
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeInt16, int16_t)},
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeInt32, int32_t)},
    {RESIZE_GRAD_V2_CPU_REG(kNumberTypeInt64, int64_t)},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ResizeGradV2, ResizeGradV2CpuKernelMod);
}  // namespace kernel
}  // namespace mindspore