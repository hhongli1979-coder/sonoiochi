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

#include "plugin/device/cpu/kernel/interpolate_cpu_kernel.h"
#include <algorithm>
#include <functional>
#include "mindspore/core/ops/interpolate.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"
#include "kernel/common_utils.h"

namespace {

struct AlignCornersFunc {
  float operator()(const float &new_x, const int &old_length, const int &new_length) const {
    return new_x * (old_length - 1) / (new_length - 1);
  }
};
struct AsymmetricFunc {
  float operator()(const float &new_x, const int &old_length, const int &new_length) const {
    return new_x * old_length / new_length - 1;
  }
};
struct HalfPixelFunc {
  float operator()(const float &new_x, const int &old_length, const int &new_length) const {
    return (new_x + 0.5) * old_length / new_length - 0.5;
  }
};

}  // namespace
namespace mindspore::kernel {
constexpr auto kInterpolate = "Interpolate";
constexpr const size_t kInterpolateInputsNum = 2;
constexpr const size_t kInterpolateOutputsNum = 1;
constexpr const size_t kInterpolateNewShapeSize = 4;

void InterpolateCpuKernelMod::ComputeInterpolationCaches(const size_t out_size, const size_t in_size,
                                                         CoordinateTransformationFunc &func,
                                                         CachedInterpolation *interpolation) {
  interpolation[out_size].lower = 0;
  interpolation[out_size].upper = 0;
  for (size_t i = 0; i <= out_size - 1; ++i) {
    const float in = func(i, in_size, out_size);
    const float in_f = std::floor(in);
    interpolation[i].lower = std::max(static_cast<size_t>(in_f), static_cast<size_t>(0));
    interpolation[i].upper = std::min(static_cast<size_t>(std::ceil(in)), in_size - 1);
    interpolation[i].lerp = in - in_f;
  }
}

template <typename T>
bool InterpolateCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInterpolateInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kInterpolateOutputsNum, kernel_name_);
  T *input = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(input, false);
  auto size_input = inputs[kIndex1];
  int64_t *new_shape_data = reinterpret_cast<int64_t *>(size_input->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(new_shape_data, false);
  float *output = reinterpret_cast<float *>(outputs[kIndex0]->addr);
  MS_ERROR_IF_NULL_W_RET_VAL(output, false);

  size_t new_shape_data_size = size_input->size;
  if (new_shape_data_size != kInterpolateNewShapeSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', new shape data should be " << kInterpolateNewShapeSize
                  << ", but got " << new_shape_data_size;
    return false;
  }

  size_t out_width = LongToSize(new_shape_data[0]);

  if (out_width == in_width_) {
    for (size_t i = 0; i < input_elements_num_; ++i) {
      output[i] = static_cast<float>(input[i]);
    }
    return true;
  }

  std::vector<CachedInterpolation> xs(out_width + 1);
  ComputeInterpolationCaches(out_width, in_width_, coordinate_transformation_func_, xs.data());

  T *cur_input_addr = input;
  float *cur_output_addr = output;
  for (size_t b = 0; b < batch_size_; ++b) {
    for (size_t c = 0; c < channel_; ++c) {
      for (size_t w = 0; w < out_width; ++w) {
        const size_t xs_lower = xs[w].lower;
        const size_t xs_upper = xs[w].upper;
        const float xs_lerp = static_cast<float>(xs[w].lerp);
        const float left(static_cast<float>(cur_input_addr[xs_lower]));
        const float right(static_cast<float>(cur_input_addr[xs_upper]));
        cur_output_addr[w] = ComputeLerpLinear(left, right, xs_lerp);
      }
      cur_input_addr += in_width_;
      cur_output_addr += out_width;
    }
    cur_input_addr += in_width_ * channel_;
    cur_output_addr += out_width * channel_;
  }
  return true;
}

#define UPSAMPLE_LINEAR_1D_CPU_REG(MS_T, T)                                                         \
  KernelAttr().AddInputAttr(MS_T).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32), \
    &InterpolateCpuKernelMod::LaunchKernel<T>

const std::vector<std::pair<KernelAttr, InterpolateCpuKernelMod::KernelRunFunc>> &InterpolateCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, InterpolateCpuKernelMod::KernelRunFunc>> func_list = {
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeInt8, int8_t)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeUInt8, uint8_t)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeInt8, int16_t)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeUInt16, uint16_t)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeInt32, int32_t)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeInt64, int64_t)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeFloat16, float16)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeFloat32, float)},
    {UPSAMPLE_LINEAR_1D_CPU_REG(kNumberTypeFloat64, double)},
  };
  return func_list;
}

InterpolateCpuKernelMod::CoordinateTransformationFunc InterpolateCpuKernelMod::ChooseCoordinateTransformationFunc(
  CoordinateTransformationMode coordinate_transformation_mode) {
  switch (coordinate_transformation_mode) {
    case ALIGN_CORNERS: {
      return AlignCornersFunc();
    };
    case HALF_PIXEL: {
      return HalfPixelFunc();
    };
    case ASYMMETRIC: {
      return AsymmetricFunc();
    }
    default:
      return AlignCornersFunc();
  }
}

bool InterpolateCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Interpolate>(base_operator);
  MS_ERROR_IF_NULL_W_RET_VAL(kernel_ptr, false);

  kernel_name_ = kernel_ptr->name();
  if (inputs.size() != kInterpolateInputsNum || outputs.size() != kInterpolateOutputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input and output size must be " << kInterpolateInputsNum << " and "
                  << kInterpolateOutputsNum << ", but got " << inputs.size() << " and " << outputs.size();
    return false;
  }

  std::string coordinate_transformation_mode = kernel_ptr->get_coordinate_transformation_mode();
  if (coordinate_transformation_mode == "align_corners") {
    coordinate_transformation_mode_ = ALIGN_CORNERS;
  } else if (coordinate_transformation_mode == "half_pixel") {
    coordinate_transformation_mode_ = HALF_PIXEL;
  } else if (coordinate_transformation_mode == "asymmetric") {
    coordinate_transformation_mode_ = ASYMMETRIC;
  } else {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', coordinate_transformation_mode: " << coordinate_transformation_mode
                  << " not support now.";
    return false;
  }

  coordinate_transformation_func_ = ChooseCoordinateTransformationFunc(coordinate_transformation_mode_);

  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  return true;
}

int InterpolateCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = 0;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost)) != 0) {
    return ret;
  }
  std::vector<int64_t> shape_ = inputs[kIndex0]->GetShapeVector();
  batch_size_ = LongToSize(shape_[0]);
  channel_ = LongToSize(shape_[1]);
  in_width_ = LongToSize(shape_[2]);
  return KRET_OK;
}

MS_KERNEL_FACTORY_REG_BY_CREATOR(NativeCpuKernelMod, Interpolate,
                                 []() { return std::make_shared<InterpolateCpuKernelMod>(kInterpolate); });
}  // namespace mindspore::kernel
