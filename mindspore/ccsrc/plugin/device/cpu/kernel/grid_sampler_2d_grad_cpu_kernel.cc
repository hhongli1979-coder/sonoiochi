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
#include "plugin/device/cpu/kernel/grid_sampler_2d_grad_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace {
const size_t kDataSizeThreshold = 64 * 1024;
const size_t kZero = 0;
const size_t kOne = 1;
const size_t kTwo = 2;
const size_t kThree = 3;
const size_t kFour = 4;
bool flag = false;
}  // namespace

namespace mindspore {
namespace kernel {
void GridSampler2DGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  grad_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kZero);
  x_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kOne);
  grid_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kTwo);
  dx_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, kZero);
  dgrid_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, kOne);
  dx_size_ = dx_shape_[kZero] * dx_shape_[kOne] * dx_shape_[kTwo] * dx_shape_[kThree];
  grid_size_ = grid_shape_[kZero] * grid_shape_[kOne] * grid_shape_[kTwo] * grid_shape_[kThree];
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kZero);
  size_t stride_tmp = kOne;
  auto stride_compute = [&](std::vector<size_t> &stride, std::vector<size_t> shape) {
    for (size_t i = kThree; i > -kOne; i--) {
      stride.insert(stride.begin(), stride_tmp);
      stride_tmp *= shape[i];
    }
    stride_tmp = kOne;
  };
  stride_compute(grad_stride_, grad_shape_);
  stride_compute(x_stride_, x_shape_);
  stride_compute(grid_stride_, grid_shape_);
  stride_compute(dx_stride_, dx_shape_);
  stride_compute(dgrid_stride_, dgrid_shape_);
  interpolation_mode = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "interpolation_mode");
  padding_mode = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "padding_mode");
  align_corners = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "align_corners");
}

bool GridSampler2DGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat16) {
    flag = true;
    LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "Input dtype only support float16 and float32!";
  }
  return true;
}

template <typename T>
void GridSampler2DGradCpuKernelMod::BilinearKernel(std::vector<T *> addr, std::vector<float> location, std::vector<float> mult,
                                                   std::vector<size_t> ptr) {
  float x = location[kZero], y = location[kOne];
  int64_t x_nw = static_cast<int64_t>(std::floor(x));
  int64_t y_nw = static_cast<int64_t>(std::floor(y));
  int64_t x_ne = x_nw + kOne, y_ne = y_nw;
  int64_t x_sw = x_nw, y_sw = y_nw + kOne;
  int64_t x_se = x_nw + kOne, y_se = y_nw + kOne;
  T nw = static_cast<T>((x_se - x) * (y_se - y)), ne = static_cast<T>((x - x_sw) * (y_sw - y));
  T sw = static_cast<T>((x_ne - x) * (y - y_ne)), se = static_cast<T>((x - x_nw) * (y - y_nw));
  T gx = static_cast<T>(kZero), gy = static_cast<T>(kZero);
  for (size_t c = kZero; c < x_shape_[kOne];
       c++, ptr[kZero] += grad_stride_[kOne], ptr[kOne] += x_stride_[kOne], ptr[kTwo] += dx_stride_[kOne]) {
    T grad_out = addr[kZero][ptr[kZero]];
    safe_add_2d(&addr[kTwo][ptr[kTwo]], y_nw, x_nw, dx_stride_[kTwo], dx_stride_[kThree],
                x_shape_[kTwo], x_shape_[kThree], nw * grad_out);
    safe_add_2d(&addr[kTwo][ptr[kTwo]], y_ne, x_ne, dx_stride_[kTwo], dx_stride_[kThree],
                x_shape_[kTwo], x_shape_[kThree], ne * grad_out);
    safe_add_2d(&addr[kTwo][ptr[kTwo]], y_sw, x_sw, dx_stride_[kTwo], dx_stride_[kThree],
                x_shape_[kTwo], x_shape_[kThree], sw * grad_out);
    safe_add_2d(&addr[kTwo][ptr[kTwo]], y_se, x_se, dx_stride_[kTwo], dx_stride_[kThree],
                x_shape_[kTwo], x_shape_[kThree], se * grad_out);
    if (within_bounds_2d(y_nw, x_nw, x_shape_[kTwo], x_shape_[kThree])) {
      size_t offset = ptr[kOne] + y_nw * x_stride_[kTwo] + x_nw * x_stride_[kThree];
      T nw_val = addr[kOne][offset];
      gx -= nw_val * (static_cast<T>(y_se - y)) * grad_out;
      gy -= nw_val * (static_cast<T>(x_se - x)) * grad_out;
    }
    if (within_bounds_2d(y_ne, x_ne, x_shape_[kTwo], x_shape_[kThree])) {
      size_t offset = ptr[kOne] + y_ne * x_stride_[kTwo] + x_ne * x_stride_[kThree];
      T ne_val = addr[kOne][offset];
      gx += ne_val * (static_cast<T>(y_sw - y)) * grad_out;
      gy -= ne_val * (static_cast<T>(x - x_sw)) * grad_out;
    }
    if (within_bounds_2d(y_sw, x_sw, x_shape_[kTwo], x_shape_[kThree])) {
      size_t offset = ptr[kOne] + y_sw * x_stride_[kTwo] + x_sw * x_stride_[kThree];
      T sw_val = addr[kOne][offset];
      gx -= sw_val * (static_cast<T>(y - y_ne)) * grad_out;
      gy += sw_val * (static_cast<T>(x_ne - x)) * grad_out;
    }
    if (within_bounds_2d(y_se, x_se, x_shape_[kTwo], x_shape_[kThree])) {
      size_t offset = ptr[kOne] + y_se * x_stride_[kTwo] + x_se * x_stride_[kThree];
      T se_val = addr[kOne][offset];
      gx += se_val * (static_cast<T>(y - y_nw)) * grad_out;
      gy += se_val * (static_cast<T>(x - x_nw)) * grad_out;
    }
  }
  addr[kThree][ptr[kThree]] = static_cast<T>(mult[kZero]) * gx;
  addr[kThree][ptr[kThree] + kOne] = static_cast<T>(mult[kOne]) * gy;
}

template <typename T>
void GridSampler2DGradCpuKernelMod::ComputeTask(T *grad_addr, T *x_addr, T *grid_addr, T *dx_addr, T *dgrid_addr,
                                                const size_t &n) {
  size_t grid_ptr_N = n * grid_stride_[kZero];
  size_t dgrid_ptr_NDHW = n * dgrid_stride_[kZero];
  for (size_t d = kZero; d < grid_shape_[kOne]; d++) {
    for (size_t h = kZero; h < grid_shape_[kTwo]; h++) {
      for (size_t w = kZero; w < grid_shape_[kThree]; w++, dgrid_ptr_NDHW += dgrid_stride_[kThree]) {
        size_t grid_ptr_NDHW = grid_ptr_N + d * grid_stride_[kOne] + h * grid_stride_[kTwo] + w * grid_stride_[kThree];
        float x = static_cast<float>(grid_addr[grid_ptr_NDHW]);
        float y = static_cast<float>(grid_addr[grid_ptr_NDHW + grid_stride_[kThree]]);
        float gx_mult, gy_mult;
        x = grid_sampler_compute_source_index_set_grad(x, x_shape_[kThree], padding_mode, align_corners, &gx_mult);
        y = grid_sampler_compute_source_index_set_grad(y, x_shape_[kTwo], padding_mode, align_corners, &gy_mult);
        if (interpolation_mode == "bilinear") {  
          size_t grad_ptr_NCDHW =
            n * grad_stride_[kZero] + d * grad_stride_[kTwo] + h * grad_stride_[kThree];
          size_t dx_ptr_NC = n * dx_stride_[kZero], x_ptr_NC = n * x_stride_[kZero];
          std::vector<T *> addr = {grad_addr, x_addr, dx_addr, dgrid_addr};
          std::vector<float> location = {x, y};
          std::vector<float> mult = {gx_mult, gy_mult};
          std::vector<size_t> ptr = {grad_ptr_NCDHW, x_ptr_NC, dx_ptr_NC, dgrid_ptr_NDHW};
          BilinearKernel<T>(addr, location, mult, ptr);
        } else if (interpolation_mode == "nearest") {
          int64_t x_nearest = static_cast<int64_t>(std::round(x));
          int64_t y_nearest = static_cast<int64_t>(std::round(y));
          size_t grad_ptr_NCDHW =
            n * grad_stride_[kZero] + d * grad_stride_[kTwo] + h * grad_stride_[kThree];
          size_t dx_ptr_NC = n * dx_stride_[kZero];
          for (size_t c = kZero; c < x_shape_[kOne];
               c++, grad_ptr_NCDHW += grad_stride_[kOne], dx_ptr_NC += dx_stride_[kOne]) {
            safe_add_2d(&dx_addr[dx_ptr_NC], y_nearest, x_nearest, dx_stride_[kTwo], dx_stride_[kThree],
                        x_shape_[kTwo], x_shape_[kThree],
                        grad_addr[grad_ptr_NCDHW]);
          }
          dgrid_addr[dgrid_ptr_NDHW] = static_cast<T>(kZero);
          dgrid_addr[dgrid_ptr_NDHW + kOne] = static_cast<T>(kZero);
        }
      }
    }
  }
}

template <typename T>
void GridSampler2DGradCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &outputs) {
  auto grad_data_addr = reinterpret_cast<T *>(inputs[kZero]->addr);
  auto x_data_addr = reinterpret_cast<T *>(inputs[kOne]->addr);
  auto grid_data_addr = reinterpret_cast<T *>(inputs[kTwo]->addr);
  auto dx_data_addr = reinterpret_cast<T *>(outputs[kZero]->addr);
  auto dgrid_data_addr = reinterpret_cast<T *>(outputs[kOne]->addr);
  size_t loop_count = x_shape_[kZero];
  for (size_t i = kZero; i < dx_size_; i++) {
    dx_data_addr[i] = static_cast<T>(kZero);
  }
  auto task = [&](size_t start, size_t end) {
    for (size_t n = start; n < end; n++) {
      ComputeTask<T>(grad_data_addr, x_data_addr, grid_data_addr, dx_data_addr, dgrid_data_addr, n);
    }
  };
  if (grid_size_ * sizeof(T) < kDataSizeThreshold) {
    task(kZero, loop_count);
  } else {
    CPUKernelUtils::ParallelFor(task, loop_count);
  }
}

//template <typename T>
float GridSampler2DGradCpuKernelMod::grid_sampler_compute_source_index_set_grad(float coord, size_t size,
                                                                            std::string padding_mode,
                                                                            bool align_corners, float *grad_x) {
  float grad_clip, grad_refl;
  if (align_corners) {
    *grad_x = static_cast<float>(size - kOne) / kTwo;
    coord = ((coord + kOne) / kTwo) * (size - kOne);
  } else {
    *grad_x = static_cast<float>(size) / kTwo;
    coord = ((coord + kOne) * size - kOne) / kTwo;
  }
  if (padding_mode == "border") {
    coord = clip_coordinates_set_grad(coord, size, &grad_clip);
    *grad_x = (*grad_x) * grad_clip;
  } else if (padding_mode == "reflection") {
    if (align_corners) {
      coord = reflect_coordinates_set_grad(coord, kZero, kTwo * (size - kOne), &grad_refl);
    } else {
      coord = reflect_coordinates_set_grad(coord, -kOne, kTwo * size - kOne, &grad_refl);
    }
    coord = clip_coordinates_set_grad(coord, size, &grad_clip);
    *grad_x = (*grad_x) * grad_refl * grad_clip;
  }
  return coord;
}

template <typename T>
T GridSampler2DGradCpuKernelMod::clip_coordinates_set_grad(T x, int64_t clip_limit, T *grad_x) {
  if (x <= static_cast<T>(kZero)) {
    *grad_x = static_cast<T>(kZero);
    return static_cast<T>(kZero);
  } else {
    T max = static_cast<T>(clip_limit - kOne);
    if (x >= max) {
      *grad_x = static_cast<T>(kZero);
      return max;
    } else {
      *grad_x = static_cast<T>(kOne);
      return x;
    }
  }
}

template <typename T>
T GridSampler2DGradCpuKernelMod::reflect_coordinates_set_grad(T x, int64_t twice_low, int64_t twice_high, T *grad_x) {
  if (twice_low == twice_high) {
    *grad_x = static_cast<T>(kZero);
    return static_cast<T>(kZero);
  }
  int64_t grad_x_mult_;
  T min = static_cast<T>(twice_low) / kTwo;
  T span = static_cast<T>(twice_high - twice_low) / kTwo;
  x = x - min;
  if (x < static_cast<T>(kZero)) {
    grad_x_mult_ = -kOne;
    x = -x;
  } else {
    grad_x_mult_ = kOne;
  }
  T extra = std::fmod(x, span);
  int64_t flips = static_cast<int64_t>(std::floor(x / span));
  if (flips % kTwo == kZero) {
    *grad_x = static_cast<T>(grad_x_mult_);
    return extra + min;
  } else {
    *grad_x = static_cast<T>(-grad_x_mult_);
    return span - extra + min;
  }
}

template <typename T>
void GridSampler2DGradCpuKernelMod::safe_add_2d(T *data, int64_t h, int64_t w, size_t sH,
                                                size_t sW, size_t H, size_t W, T delta) {
  if (within_bounds_2d(h, w, H, W)) {
    data[h * sH + w * sW] += delta;
  }
}

bool GridSampler2DGradCpuKernelMod::within_bounds_2d(int64_t h, int64_t w, size_t H, size_t W) {
  int64_t iH = static_cast<int64_t>(H);
  int64_t iW = static_cast<int64_t>(W);
  return h >= 0 && h < iH && w >= 0 && w < iW;
}
}  // namespace kernel
}  // namespace mindspore
