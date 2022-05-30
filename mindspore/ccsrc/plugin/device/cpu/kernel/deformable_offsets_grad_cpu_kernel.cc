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
#include "plugin/device/cpu/kernel/deformable_offsets_grad_cpu_kernel.h"
#include <utility>
#include <set>
#include <map>
#include <functional>
#include "abstract/utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "mindspore/core/ops/grad/deformable_offsets_grad.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputNum = 3;
constexpr size_t kOutputNum = 2;

constexpr size_t kGradIndex = 0;
constexpr size_t kXIndex = 1;
constexpr size_t kOffsetIndex = 2;
constexpr size_t kGradXIndex = 0;
constexpr size_t kGradOffsetIndex = 1;

constexpr size_t kPadNum = 4;
constexpr size_t kStrideNum = 4;
constexpr size_t kDilationNum = 4;
constexpr size_t kKernelSizeNum = 2;

constexpr size_t kPadTopIndex = 0;
constexpr size_t kPadLeftIndex = 2;
constexpr size_t kStrideHIndex = 2;
constexpr size_t kStrideWIndex = 3;
constexpr size_t kDilationHIndex = 2;
constexpr size_t kDilationWIndex = 3;
constexpr size_t kKernelHIndex = 0;
constexpr size_t kKernelWIndex = 1;

constexpr size_t kCIndexForNCHW = 1;
constexpr size_t kHIndexForNCHW = 2;
constexpr size_t kWIndexForNCHW = 3;

constexpr size_t kHIndexForNHWC = 1;
constexpr size_t kWIndexForNHWC = 2;
constexpr size_t kCIndexForNHWC = 3;
constexpr size_t kOffsetChannel = 3;

constexpr size_t kInputShapeSize = 4;

struct OffsetStride {
  size_t kernel_w_stride;
  size_t kernel_h_stride;
  size_t deformable_group_stride;
  size_t position_stride;
  size_t offset_w_stride;
  size_t offset_h_stride;
  size_t n_stride;
};

struct GradStride {
  size_t deformable_group_channel_stride;
  size_t deformable_group_stride;
  size_t kernel_w_stride;
  size_t offset_w_stride;
  size_t kernel_h_stride;
  size_t offset_h_stride;
  size_t n_stride;
};

struct OffsetIndex {
  size_t kernel_j;
  size_t kernel_i;
  size_t deformable_group_i;
  size_t offset_j;
  size_t offset_i;
  size_t n_i;

  std::string ToString() const {
    std::ostringstream buffer;
    buffer << "offset_j:" << offset_j << "\n";
    buffer << "offset_i:" << offset_i << "\n";
    buffer << "kernel_j:" << kernel_j << "\n";
    buffer << "kernel_i:" << kernel_i << "\n";
    buffer << "deformable_group_i:" << deformable_group_i << "\n";
    buffer << "n_i:" << n_i << "\n";
    return buffer.str();
  }
};
}  // namespace

template <typename T>
void MsAtomicAdd(T *output_grad_x, size_t output_grad_base_pos, T added_value) {
  std::cout << "Add output grad_x,index:" << output_grad_base_pos << ",added_value:" << added_value << std::endl;
  output_grad_x[output_grad_base_pos] += added_value;
}

std::mutex mutex_;
template <typename T>
void DeformableOffsetGradKernel(const OffsetIndex &offset_index, const OffsetStride &offset_stride,
                                const GradStride &grad_stride, const DeformableOffsetGradDims &dims, T *input_x,
                                T *input_offset, T *input_grad, T *output_grad_x, T *output_grad_offset, size_t index = 0) {
  std::cout << "====================================="<< index << "======================================================="
            << std::endl;
  std::cout << "Offset_index:"
            << "\n"
            << offset_index.ToString();
  size_t offset_index_i =
    offset_index.n_i * offset_stride.n_stride +
    offset_index.deformable_group_i * offset_stride.deformable_group_stride +
    offset_index.kernel_i * offset_stride.kernel_h_stride + offset_index.kernel_j * offset_stride.kernel_w_stride +
    offset_index.offset_i * offset_stride.offset_h_stride + offset_index.offset_j * offset_stride.offset_w_stride;
  std::cout << "offset_index_i:" << offset_index_i << std::endl;
  size_t offset_index_j = offset_index_i + offset_stride.position_stride;
  std::cout << "offset_index_j:" << offset_index_j << std::endl;
  size_t offset_index_weight = offset_index_i + 2 * offset_stride.position_stride;
  std::cout << "offset_index_weight:" << offset_index_weight << std::endl;
  float offset_i = static_cast<float>(input_offset[offset_index_i]);
  float offset_j = static_cast<float>(input_offset[offset_index_j]);
  float scale_weight = static_cast<float>(input_offset[offset_index_weight]);
  std::cout << "offset_i:" << offset_i << std::endl;
  std::cout << "offset_j:" << offset_j << std::endl;
  std::cout << "scale_weight:" << scale_weight << std::endl;

  float ceil_offset_i = ceilf(offset_i);
  float ceil_offset_j = ceilf(offset_j);
  float floor_offset_i = ceil_offset_i - 1;
  float floor_offset_j = ceil_offset_j - 1;
  std::cout << "ceil_offset_i:" << ceil_offset_i << "\n"
            << "ceil_offset_j:" << ceil_offset_j << "\n"
            << "floor_offset_i:" << floor_offset_i << "\n"
            << "floor_offset_j:" << floor_offset_j << "\n";
  size_t input_i = offset_index.offset_i * dims.stride_h - dims.pad_top + offset_index.kernel_i * dims.dilation_h;
  size_t input_j = offset_index.offset_j * dims.stride_w - dims.pad_left + offset_index.kernel_j * dims.dilation_w;
  std::cout << "input_i:" << input_j << ",input_j:" << input_j;
  float floor_i = input_i + floor_offset_i;
  float floor_j = input_j + floor_offset_j;
  float ceil_i = input_i + ceil_offset_i;
  float ceil_j = input_j + ceil_offset_j;
  std::cout << "\nfloor_i:" << floor_i << "\n"
            << "floor_j:" << floor_j << "\n"
            << "ceil_i:" << ceil_i << "\n"
            << "ceil_j:" << ceil_j << "\n";

  float ceil_weight_i = offset_i + 1 - ceil_offset_i;
  float ceil_weight_j = offset_j + 1 - ceil_offset_j;
  float floor_weight_i = 1 - ceil_weight_i;
  float floor_weight_j = 1 - ceil_weight_j;
  std::cout << "\nceil_weight_i:" << ceil_weight_i << "\n"
            << "ceil_weight_j:" << ceil_weight_j << "\n"
            << "floor_weight_i:" << floor_weight_i << "\n"
            << "floor_weight_j:" << floor_weight_j << "\n";

  float floor_floor_weight = floor_weight_i * floor_weight_j;
  float ceil_floor_weight = ceil_weight_i * floor_weight_j;
  float floor_ceil_weight = floor_weight_i * ceil_weight_j;
  float ceil_ceil_weight = ceil_weight_i * ceil_weight_j;
  std::cout << "\nfloor_floor_weight:" << floor_floor_weight << "\n"
            << "ceil_floor_weight:" << ceil_floor_weight << "\n"
            << "floor_ceil_weight:" << floor_ceil_weight << "\n"
            << "ceil_ceil_weight:" << ceil_ceil_weight << "\n";

  size_t input_grad_base_pos =
    offset_index.n_i * grad_stride.n_stride + offset_index.offset_i * grad_stride.offset_h_stride +
    offset_index.offset_j * grad_stride.offset_w_stride + offset_index.kernel_i * grad_stride.kernel_h_stride +
    offset_index.kernel_j * grad_stride.kernel_w_stride +
    offset_index.deformable_group_i * grad_stride.deformable_group_stride;
  std::cout << "input_grad_base_pos:" << input_grad_base_pos << std::endl;

  size_t output_grad_base_pos =
    offset_index.n_i * grad_stride.n_stride + offset_index.deformable_group_i * grad_stride.deformable_group_stride;
  std::cout << "output_grad_base_pos:" << input_grad_base_pos << std::endl;

  bool floor_floor_valid = false;
  bool ceil_floor_valid = false;
  bool floor_ceil_valid = false;
  bool ceil_ceil_valid = false;
  if (floor_i >= 0 && floor_i < dims.x_h) {
    if (floor_j >= 0 && floor_j < dims.x_w) {
      floor_floor_valid = true;
    }
    if (ceil_j >= 0 && ceil_j < dims.x_w) {
      floor_ceil_valid = true;
    }
  }

  if (ceil_i >= 0 && ceil_i < dims.x_h) {
    if (floor_j >= 0 && floor_j < dims.x_w) {
      ceil_floor_valid = true;
    }
    if (ceil_j >= 0 && ceil_j < dims.x_w) {
      ceil_ceil_valid = true;
    }
  }

  for (size_t channel = 0; channel < dims.deformable_group_channel; ++channel) {
    float grad =
      static_cast<float>(input_grad[input_grad_base_pos + channel * grad_stride.deformable_group_channel_stride]);
    float grad_scale = grad * scale_weight;
    std::cout << "grad_scale_index:" << input_grad_base_pos + channel * grad_stride.deformable_group_channel_stride
              << ",grad_scale:" << grad_scale << std::endl;
    float tmp_output_grad_pos = output_grad_base_pos + channel * grad_stride.deformable_group_channel_stride;
    std::cout << "tmp_output_grad_pos:" << tmp_output_grad_pos << "\n";
    float floor_floor_value = 0;
    float ceil_floor_value = 0;
    float floor_ceil_value = 0;
    float ceil_ceil_value = 0;
    size_t output_grad_pos = 0;

    if (floor_floor_valid) {
      output_grad_pos =
        tmp_output_grad_pos + floor_i * grad_stride.kernel_h_stride + floor_j * grad_stride.kernel_w_stride;
      std::cout << "floor_floor_valid output_grad_pos:" << output_grad_pos << "\n";
      floor_floor_value = static_cast<float>(input_x[output_grad_pos]);
      MsAtomicAdd(output_grad_x, output_grad_pos, static_cast<T>(grad_scale * floor_floor_weight));
    }

    if (ceil_floor_valid) {
      output_grad_pos =
        tmp_output_grad_pos + ceil_i * grad_stride.kernel_h_stride + floor_j * grad_stride.kernel_w_stride;
      std::cout << "ceil_floor_valid output_grad_pos:" << output_grad_pos << "\n";
      ceil_floor_value = static_cast<float>(input_x[output_grad_pos]);
      MsAtomicAdd(output_grad_x, output_grad_pos, static_cast<T>(grad_scale * ceil_floor_weight));
    }

    if (floor_ceil_valid) {
      output_grad_pos =
        tmp_output_grad_pos + floor_i * grad_stride.kernel_h_stride + ceil_j * grad_stride.kernel_w_stride;
      std::cout << "floor_ceil_valid output_grad_pos:" << output_grad_pos << "\n";
      floor_ceil_value = static_cast<float>(input_x[output_grad_pos]);
      MsAtomicAdd(output_grad_x, output_grad_pos, static_cast<T>(grad_scale * floor_ceil_weight));
    }

    if (ceil_ceil_valid) {
      output_grad_pos =
        tmp_output_grad_pos + ceil_i * grad_stride.kernel_h_stride + ceil_j * grad_stride.kernel_w_stride;
      std::cout << "ceil_ceil_valid output_grad_pos:" << output_grad_pos << "\n";
      ceil_ceil_value = static_cast<float>(input_x[output_grad_pos]);
      MsAtomicAdd(output_grad_x, output_grad_base_pos, static_cast<T>(grad_scale * ceil_ceil_weight));
    }

    float delta = -floor_floor_value * floor_weight_j + ceil_floor_value * floor_weight_j -
                  floor_ceil_value * ceil_weight_j + ceil_ceil_value * ceil_weight_j;
    output_grad_offset[offset_index_i] += static_cast<T>(delta * grad_scale);

    delta = -floor_floor_value * floor_weight_i + ceil_floor_value * ceil_weight_i - floor_ceil_value * floor_weight_i +
            ceil_ceil_value * ceil_weight_i;
    output_grad_offset[offset_index_j] += static_cast<T>(delta * grad_scale);

    std::cout << "floor_floor_value:" << floor_floor_value << "\n";
    std::cout << "ceil_floor_value:" << ceil_floor_value << "\n";
    std::cout << "floor_ceil_value:" << floor_ceil_value << "\n";
    std::cout << "ceil_ceil_value:" << ceil_ceil_value << "\n";
    delta = (floor_floor_value * floor_floor_weight + ceil_floor_value * ceil_floor_weight +
             floor_ceil_value * floor_ceil_weight + ceil_ceil_value * ceil_ceil_weight) *
            grad;
    output_grad_offset[offset_index_weight] += static_cast<T>(delta);
  }
}

template <typename T>
void DeformableOffsetsGradCpuKernelMod::DeformableOffsetGradNHWCKernel(size_t num_kernels,
                                                                       const DeformableOffsetGradDims &dims, T *input_x,
                                                                       T *input_offset, T *input_grad, T *output_grad_x,
                                                                       T *output_grad_offset) {
  OffsetStride offset_stride;
  offset_stride.kernel_w_stride = 1;
  offset_stride.kernel_h_stride = dims.kernel_w * offset_stride.kernel_w_stride;
  offset_stride.deformable_group_stride = dims.kernel_h * offset_stride.kernel_h_stride;
  offset_stride.position_stride = dims.deformable_group * offset_stride.deformable_group_stride;
  offset_stride.offset_w_stride = 3 * offset_stride.position_stride;
  offset_stride.offset_h_stride = dims.offset_w * offset_stride.offset_w_stride;
  offset_stride.n_stride = dims.offset_h * offset_stride.offset_h_stride;

  GradStride grad_stride;
  grad_stride.deformable_group_channel_stride = 1;
  grad_stride.deformable_group_stride = dims.deformable_group_channel * grad_stride.deformable_group_channel_stride;
  grad_stride.kernel_w_stride = dims.deformable_group * grad_stride.deformable_group_stride;
  grad_stride.offset_w_stride = dims.kernel_w * grad_stride.kernel_w_stride;
  grad_stride.kernel_h_stride = dims.offset_w * grad_stride.offset_w_stride;
  grad_stride.offset_h_stride = dims.kernel_h * grad_stride.kernel_h_stride;
  grad_stride.n_stride = dims.offset_h * grad_stride.offset_h_stride;

  OffsetIndex offset_index;
  auto task = [&offset_index, &dims, &offset_stride, &grad_stride, &input_x, &input_offset, &input_grad, &output_grad_x,
               &output_grad_offset](size_t start, size_t end) {
    for (size_t index = start; index < end; ++index) {
      offset_index.kernel_j = index % dims.kernel_w;
      size_t tmp = index / dims.kernel_w;
      offset_index.kernel_i = tmp % dims.kernel_h;
      tmp = tmp / dims.kernel_h;
      offset_index.deformable_group_i = tmp % dims.deformable_group;
      tmp = tmp / dims.deformable_group;
      offset_index.offset_j = tmp % dims.offset_w;
      tmp = tmp / dims.offset_w;
      offset_index.offset_i = tmp % dims.offset_h;
      offset_index.n_i = tmp / dims.offset_h;

      DeformableOffsetGradKernel(offset_index, offset_stride, grad_stride, dims, input_x, input_offset, input_grad,
                                 output_grad_x, output_grad_offset, index);
    }
  };
  task(0, num_kernels);
  // ParallelLaunchAutoSearch(task, num_kernels, this, &parallel_search_info_, pool_);
}

template <typename T>
void DeformableOffsetsGradCpuKernelMod::DeformableOffsetGradNCHWKernel(size_t num_kernels,
                                                                       const DeformableOffsetGradDims &dims, T *input_x,
                                                                       T *input_offset, T *input_grad, T *output_grad_x,
                                                                       T *output_grad_offset) {
  OffsetStride offset_stride;
  offset_stride.offset_w_stride = 1;
  offset_stride.offset_h_stride = dims.offset_w * offset_stride.offset_w_stride;
  offset_stride.kernel_w_stride = dims.offset_h * offset_stride.offset_h_stride;
  offset_stride.kernel_h_stride = dims.kernel_w * offset_stride.kernel_w_stride;
  offset_stride.deformable_group_stride = dims.kernel_h * offset_stride.kernel_h_stride;
  offset_stride.position_stride = dims.deformable_group * offset_stride.deformable_group_stride;
  offset_stride.n_stride = 3 * offset_stride.position_stride;

  GradStride grad_stride;
  grad_stride.kernel_w_stride = 1;
  grad_stride.offset_w_stride = dims.kernel_w * grad_stride.kernel_w_stride;
  grad_stride.kernel_h_stride = dims.offset_w * grad_stride.offset_w_stride;
  grad_stride.offset_h_stride = dims.kernel_h * grad_stride.kernel_h_stride;
  grad_stride.deformable_group_channel_stride = dims.offset_h * grad_stride.offset_h_stride;
  grad_stride.deformable_group_stride = dims.deformable_group_channel * grad_stride.deformable_group_channel_stride;
  grad_stride.n_stride = dims.deformable_group * grad_stride.deformable_group_stride;

  OffsetIndex offset_index;

  auto task = [&offset_index, &dims, &offset_stride, &grad_stride, &input_x, &input_offset, &input_grad, &output_grad_x,
               &output_grad_offset](size_t start, size_t end) {
    for (size_t index = start; index < end; ++index) {
      offset_index.offset_j = index % dims.offset_w;
      size_t tmp = index / dims.offset_w;
      offset_index.offset_i = tmp % dims.offset_h;
      tmp = tmp / dims.offset_h;
      offset_index.kernel_j = tmp % dims.kernel_w;
      tmp = tmp / dims.kernel_w;
      offset_index.kernel_i = tmp % dims.kernel_h;
      tmp = tmp / dims.kernel_h;
      offset_index.deformable_group_i = tmp % dims.deformable_group;
      offset_index.n_i = tmp / dims.deformable_group;

      DeformableOffsetGradKernel(offset_index, offset_stride, grad_stride, dims, input_x, input_offset, input_grad,
                                 output_grad_x, output_grad_offset,index);
    }
  };
  task(0, num_kernels);
  //ParallelLaunchAutoSearch(task, num_kernels, this, &parallel_search_info_, pool_);
}

bool DeformableOffsetsGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                             const std::vector<KernelTensorPtr> &inputs,
                                             const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  deformable_kernel_operator_ = std::make_shared<ops::DeformableOffsetsGrad>(base_operator->GetPrim());

  CheckInOutNum(inputs.size(), outputs.size());
  auto match_result = MatchKernelFunc(base_operator, inputs, outputs);
  if (!match_result) {
    return false;
  }
  GetDataFormat();
  //  GetDataType(inputs);
  //  if (data_type_ == TypeId::kNumberTypeFloat16) {
  //    InitSizeLists<float16>(inputs, outputs);
  //  } else if (data_type_ == TypeId::kNumberTypeFloat32) {
  //    InitSizeLists<float>(inputs, outputs);
  //  } else {
  //    std::cout << "Unsupported data type:" << data_type_;
  //    return false;
  //  }

  return true;
}

bool DeformableOffsetsGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                               const std::vector<kernel::AddressPtr> &workspace,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  return kernel_func_(this, inputs, workspace, outputs);
}

template <typename T>
bool DeformableOffsetsGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                     const std::vector<kernel::AddressPtr> &workspace,
                                                     const std::vector<kernel::AddressPtr> &outputs) {
  const size_t num_kernels = dims_.x_n * dims_.grad_h * dims_.grad_w * dims_.deformable_group;
  auto *input_grad = reinterpret_cast<T *>(inputs[kGradIndex]->addr);
  auto *input_x = reinterpret_cast<T *>(inputs[kXIndex]->addr);
  auto *input_offset = reinterpret_cast<T *>(inputs[kOffsetIndex]->addr);
  auto *output_grad_x = reinterpret_cast<T *>(outputs[kGradXIndex]->addr);
  auto output_grad_offset = reinterpret_cast<T *>(outputs[kGradOffsetIndex]->addr);
  std::cout << "Format :" << data_format_ << std::endl;
  if (data_format_ == kOpFormat_NCHW) {

    DeformableOffsetGradNCHWKernel<T>(num_kernels, dims_, input_x, input_offset, input_grad, output_grad_x,
                                      output_grad_offset);
  } else {
    DeformableOffsetGradNHWCKernel<T>(num_kernels, dims_, input_x, input_offset, input_grad, output_grad_x,
                                      output_grad_offset);
  }

  return true;
}

void DeformableOffsetsGradCpuKernelMod::ResetResource() noexcept {
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

int DeformableOffsetsGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                              const std::vector<KernelTensorPtr> &inputs,
                                              const std::vector<KernelTensorPtr> &outputs,
                                              const std::map<uint32_t, tensor::TensorPtr> &) {
  ResetResource();
  int ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  if (input_size_list_.size() != kInputNum || output_size_list_.size() != kOutputNum) {
    std::cout << kernel_name_ << " resize : input and output size should be " << kInputNum << " and " << kOutputNum
              << ", but get " << input_size_list_.size() << " and " << output_size_list_.size();
    return KRET_RESIZE_FAILED;
  }
  SetDims(base_operator, inputs, outputs);
  return KRET_OK;
}

using KernelAttrAndFuncList =
  const std::vector<std::pair<KernelAttr, DeformableOffsetsGradCpuKernelMod::KernelRunFunc>>;
KernelAttrAndFuncList &DeformableOffsetsGradCpuKernelMod::GetFuncList() const {
  static KernelAttrAndFuncList kernel_attr_and_func_list = {{KernelAttr()
                                                               .AddInputAttr(kNumberTypeFloat16)
                                                               .AddInputAttr(kNumberTypeFloat16)
                                                               .AddInputAttr(kNumberTypeFloat16)
                                                               .AddOutputAttr(kNumberTypeFloat16)
                                                               .AddOutputAttr(kNumberTypeFloat16),
                                                             &DeformableOffsetsGradCpuKernelMod::LaunchKernel<float16>},
                                                            {KernelAttr()
                                                               .AddInputAttr(kNumberTypeFloat32)
                                                               .AddInputAttr(kNumberTypeFloat32)
                                                               .AddInputAttr(kNumberTypeFloat32)
                                                               .AddOutputAttr(kNumberTypeFloat32)
                                                               .AddOutputAttr(kNumberTypeFloat32),
                                                             &DeformableOffsetsGradCpuKernelMod::LaunchKernel<float>}};

  return kernel_attr_and_func_list;
}  // namespace kernel

void DeformableOffsetsGradCpuKernelMod::GetDataFormat() { data_format_ = deformable_kernel_operator_->get_format(); }

void DeformableOffsetsGradCpuKernelMod::GetDataType(const std::vector<KernelTensorPtr> &inputs) {
  data_type_ = inputs[kXIndex]->GetDtype();
}

template <typename T>
void DeformableOffsetsGradCpuKernelMod::InitSizeLists(const std::vector<KernelTensorPtr> &inputs,
                                                      const std::vector<KernelTensorPtr> &outputs) {
  // Dynamic shape situation, don't init the size list.
  for (const auto &input : inputs) {
    if (!IsValidShape(input->GetShapeVector())) {
      return;
    }
  }
  // Dynamic shape situation, don't init the size list.
  for (const auto &output : outputs) {
    if (!IsValidShape(output->GetShapeVector())) {
      return;
    }
  }
  auto grad_shape = inputs[kGradIndex]->GetShapeVector();
  auto elem_size = CheckAndGetSize<T>(grad_shape);
  input_size_list_.emplace_back(elem_size);

  auto x_shape = inputs[kXIndex]->GetShapeVector();
  elem_size = CheckAndGetSize<T>(x_shape);
  dims_.x_n = x_shape[0];
  input_size_list_.emplace_back(elem_size);

  auto offset_shape = inputs[kOffsetIndex]->GetShapeVector();
  elem_size = CheckAndGetSize<T>(offset_shape);
  input_size_list_.emplace_back(elem_size);

  auto grad_x_shape = outputs[kGradXIndex]->GetShapeVector();
  grad_x_size_ = CheckAndGetSize<T>(grad_x_shape);
  output_size_list_.emplace_back(grad_x_size_);

  auto grad_offset_shape = outputs[kGradOffsetIndex]->GetShapeVector();
  elem_size = CheckAndGetSize<T>(grad_offset_shape);
  output_size_list_.emplace_back(elem_size);
}

template <typename T>
int64_t DeformableOffsetsGradCpuKernelMod::CheckAndGetSize(const std::vector<int64_t> &input_shape) {
  if (input_shape.size() != kInputShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the input shape size must be " << kInputShapeSize
                      << ", but got " << input_shape.size();
  }
  return std::accumulate(input_shape.begin(), input_shape.end(), sizeof(T), std::multiplies<>());
}

void DeformableOffsetsGradCpuKernelMod::CheckInOutNum(size_t inputs_num, size_t outputs_num) {
  if (inputs_num != kInputNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs must be " << kInputNum << ", but got "
                      << inputs_num;
  }
  if (outputs_num != kOutputNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs must be " << kOutputNum << ", but got "
                      << outputs_num;
  }
}

void DeformableOffsetsGradCpuKernelMod::SetDims(const BaseOperatorPtr &base_operator,
                                                const std::vector<KernelTensorPtr> &inputs,
                                                const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::DeformableOffsetsGrad>(base_operator);
  if (kernel_ptr == nullptr) {
    MS_LOG(EXCEPTION) << "Cast DeformableOffsetsGrad failed!";
  }
  dims_.deformable_group = LongToSize(kernel_ptr->get_deformable_groups());
  if (dims_.deformable_group == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', deformable group must be greater than 0.";
  }
  std::vector<int64_t> pad = kernel_ptr->get_pads();
  if (pad.size() != kPadNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'pad' must be " << kPadNum << ", but got "
                      << pad.size();
  }
  dims_.pad_top = LongToSize(pad[kPadTopIndex]);
  dims_.pad_left = LongToSize(pad[kPadLeftIndex]);

  std::vector<int64_t> stride = kernel_ptr->get_strides();
  if (stride.size() != kStrideNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'stride' must be " << kStrideNum << ", but got "
                      << stride.size();
  }
  dims_.stride_h = LongToSize(stride[kStrideHIndex]);
  dims_.stride_w = LongToSize(stride[kStrideWIndex]);

  std::vector<int64_t> dilation = kernel_ptr->get_dilations();
  if (dilation.size() != kDilationNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'dilation' must be " << kDilationNum
                      << ", but got " << dilation.size();
  }
  dims_.dilation_h = LongToSize(dilation[kDilationHIndex]);
  dims_.dilation_w = LongToSize(dilation[kDilationWIndex]);

  std::vector<int64_t> ksize = kernel_ptr->get_kernel_size();
  if (ksize.size() != kKernelSizeNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'ksize' must be " << kKernelSizeNum
                      << ", but got " << ksize.size();
  }
  dims_.kernel_h = LongToSize(ksize[kKernelHIndex]);
  dims_.kernel_w = LongToSize(ksize[kKernelWIndex]);
  if (dims_.kernel_h == 0 || dims_.kernel_w == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the value of 'ksize' must be larger than 0.";
  }
  auto x_shape = inputs[kXIndex]->GetShapeVector();
  dims_.x_n = LongToSize(x_shape[0]);

  auto grad_shape = inputs[kGradIndex]->GetShapeVector();
  if (data_format_ == kOpFormat_NCHW) {
    dims_.grad_h = LongToSize(grad_shape[kHIndexForNCHW]);
    dims_.grad_w = LongToSize(grad_shape[kWIndexForNCHW]);
    dims_.x_h = LongToSize(x_shape[kHIndexForNCHW]);
    dims_.x_w = LongToSize(x_shape[kWIndexForNCHW]);
    dims_.deformable_group_channel = LongToSize(x_shape[kCIndexForNCHW]) / dims_.deformable_group;
  } else {
    dims_.grad_h = LongToSize(grad_shape[kHIndexForNHWC]);
    dims_.grad_w = LongToSize(grad_shape[kWIndexForNHWC]);
    dims_.x_h = LongToSize(x_shape[kHIndexForNHWC]);
    dims_.x_w = LongToSize(x_shape[kWIndexForNHWC]);
    dims_.deformable_group_channel = LongToSize(x_shape[kCIndexForNHWC]) / dims_.deformable_group;
  }
  dims_.offset_h = dims_.grad_h / dims_.kernel_h;
  dims_.offset_w = dims_.grad_w / dims_.kernel_w;

  auto grad_x_shape = outputs[kGradXIndex]->GetShapeVector();
  grad_x_size_ = std::accumulate(grad_x_shape.begin(), grad_x_shape.end(), type_size_, std::multiplies<size_t>());
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, DeformableOffsetsGrad, DeformableOffsetsGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
