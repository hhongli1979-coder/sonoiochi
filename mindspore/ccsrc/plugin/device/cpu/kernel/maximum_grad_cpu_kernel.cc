/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/maximum_grad_cpu_kernel.h"
#include <algorithm>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "ir/tensor.h"

using mindspore::tensor::Tensor;


namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMaximumGradInputsNum = 3;
constexpr size_t kMaximumGradOutputsNum = 2;

void CheckShape(std::vector<size_t> *shape) {
  MS_EXCEPTION_IF_NULL(shape);
  if (shape->empty()) {
    shape->push_back(1);
  }
}
}  // namespace

void MaximumGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  x_shape_ = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  y_shape_ = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  dout_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 2);
  dx_shape = common::AnfAlgo::GetOutputInferShape(kernel_node, 0);
  dy_shape = common::AnfAlgo::GetOutputInferShape(kernel_node, 1);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  CheckShape(&x_shape_);
  CheckShape(&y_shape_);
  CheckShape(&dout_shape);
}

bool MaximumGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMaximumGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMaximumGradOutputsNum, kernel_name_);
  if (dtype_ == kNumberTypeInt32) {
    LaunchKernel<int>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt32) {
    LaunchKernel<uint32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    LaunchKernel<int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt64) {
    LaunchKernel<uint64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  }
  return true;
}

template <typename T>
void MaximumGradRecTask(const T *x, const T *y, const T *dout, T *dx, T *dy, size_t dim, size_t x_index, size_t y_index,
                        size_t dout_index, const std::vector<size_t> &x_cargo, const std::vector<size_t> &y_cargo,
                        const std::vector<size_t> &dout_cargo, const std::vector<size_t> &x_shape,
                        const std::vector<size_t> &y_shape, const std::vector<size_t> &dout_shape) {
  for (size_t i = 0; i < dout_shape[dim]; i++) {
    size_t x_i = x_shape[dim] == dout_shape[dim] ? i * x_cargo[dim] : 0;
    size_t y_i = y_shape[dim] == dout_shape[dim] ? i * y_cargo[dim] : 0;
    size_t dout_i = i * dout_cargo[dim];

    if (dim == dout_shape.size() - 1) {
      if (*(x + x_index + x_i) > *(y + y_index + y_i)) {
        *(dx + x_index + x_i) += *(dout + dout_index + i);
      } else {
        *(dy + y_index + y_i) += *(dout + dout_index + i);
      }
    } else {
      MaximumGradRecTask(x, y, dout, dx, dy, dim + 1, x_index + x_i, y_index + y_i, dout_index + dout_i, x_cargo,
                         y_cargo, dout_cargo, x_shape, y_shape, dout_shape);
    }
  }
}

void GetCargo(std::vector<size_t> *cargo, const std::vector<size_t> &shape, const std::vector<size_t> &dout_shape) {
  int i = dout_shape.size() - 1;
  int j = shape.size() - 1;
  (*cargo)[i] = 1;
  for (--i; j >= 1; --i, --j) {
    (*cargo)[i] = shape[j] * (*cargo)[i + 1];
  }
  for (; i >= 0; i--) {
    (*cargo)[i] = 1;
  }
}

size_t GetTensorLen(const std::vector<size_t> &shape) {
  size_t len = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    len *= shape[i];
  }
  return len;
}

void GetShape(std::vector<size_t> *shape, const std::vector<size_t> &shape_, const std::vector<size_t> &dout_shape) {
  int k = dout_shape.size() - 1;
  int i = shape_.size() - 1;
  for (; i >= 0; i--, k--) {
    (*shape)[k] = shape_[i];
  }
}


template <typename T>
TypeId CheckType() {
  if constexpr (std::is_same_v<T, bool>) {
    return kNumberTypeBool;
  } else if constexpr (std::is_same_v<T, int8_t>) {
    return kNumberTypeInt8;
  } else if constexpr (std::is_same_v<T, int16_t>) {
    return kNumberTypeInt16;
  } else if constexpr (std::is_same_v<T, int>) {
    return kNumberTypeInt32;
  } else if constexpr (std::is_same_v<T, int64_t>) {
    return kNumberTypeInt64;
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    return kNumberTypeUInt8;
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    return kNumberTypeUInt16;
  } else if constexpr (std::is_same_v<T, uint32_t>) {
    return kNumberTypeUInt32;
  } else if constexpr (std::is_same_v<T, uint64_t>) {
    return kNumberTypeUInt64;
  } else if constexpr (std::is_same_v<T, float16>) {
    return kNumberTypeFloat16;
  } else if constexpr (std::is_same_v<T, float>) {
    return kNumberTypeFloat32;
  } else if constexpr (std::is_same_v<T, double>) {
    return kNumberTypeFloat64;
  }
  return kTypeUnknown;
}

template <typename T>
void MaximumGradCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &outputs) {
  auto data_type = CheckType<T>();
  if (data_type == kTypeUnknown) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dtype of 'input_x' should be bool, float, int, or uint, but got unsupported type.";
  }
  auto x_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto y_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto dout_addr = reinterpret_cast<T *>(inputs[2]->addr);
  auto dx_addr = reinterpret_cast<T *>(outputs[0]->addr);
  auto dy_addr = reinterpret_cast<T *>(outputs[1]->addr);
  auto x_size = std::accumulate(x_shape_.begin(), x_shape_.end(), 1, std::multiplies<size_t>());
  auto y_size = std::accumulate(y_shape_.begin(), y_shape_.end(), 1, std::multiplies<size_t>());
  auto dout_size = std::accumulate(dout_shape.begin(), dout_shape.end(), 1, std::multiplies<size_t>());
  auto dx_size = std::accumulate(dx_shape.begin(), dx_shape.end(), 1, std::multiplies<size_t>());
  auto dy_size = std::accumulate(dy_shape.begin(), dy_shape.end(), 1, std::multiplies<size_t>());

  ShapeVector x_shape_int;
  (void)std::transform(x_shape_.begin(), x_shape_.end(), std::back_inserter(x_shape_int),
                       [](const size_t &value) { return SizeToLong(value); });
  Tensor x_tensor(data_type, x_shape_int, x_addr, x_size * sizeof(T));
  std::cout << "x_tensor: " << x_tensor.ToStringNoLimit() << std::endl;

  ShapeVector y_shape_int;
  (void)std::transform(y_shape_.begin(), y_shape_.end(), std::back_inserter(y_shape_int),
                       [](const size_t &value) { return SizeToLong(value); });
  Tensor y_tensor(data_type, y_shape_int, y_addr, y_size * sizeof(T));
  std::cout << "y_tensor: " << y_tensor.ToStringNoLimit() << std::endl;

  ShapeVector dout_shape_int;
  (void)std::transform(dout_shape.begin(), dout_shape.end(), std::back_inserter(dout_shape_int),
                       [](const size_t &value) { return SizeToLong(value); });
  Tensor dout_tensor(data_type, dout_shape_int, dout_addr, dout_size * sizeof(T));
  std::cout << "dout_tensor: " << dout_tensor.ToStringNoLimit() << std::endl;

  ShapeVector dx_shape_int;
  (void)std::transform(dx_shape.begin(), dx_shape.end(), std::back_inserter(dx_shape_int),
                       [](const size_t &value) { return SizeToLong(value); });
  Tensor dx_tensor(data_type, dx_shape_int, dx_addr, dx_size * sizeof(T));
  std::cout << "dx_tensor: " << dx_tensor.ToStringNoLimit() << std::endl;

  ShapeVector dy_shape_int;
  (void)std::transform(dy_shape.begin(), dy_shape.end(), std::back_inserter(dy_shape_int),
                       [](const size_t &value) { return SizeToLong(value); });
  Tensor dy_tensor(data_type, dy_shape_int, dy_addr, dy_size * sizeof(T));
  std::cout << "dy_tensor: " << dy_tensor.ToStringNoLimit() << std::endl;

  size_t x_tensor_len = GetTensorLen(x_shape_);
  size_t y_tensor_len = GetTensorLen(y_shape_);
  size_t x_tensor_size = x_tensor_len * sizeof(T);
  size_t y_tensor_size = y_tensor_len * sizeof(T);
  auto res_dx = memset_s(dx_addr, x_tensor_size, 0, x_tensor_size);
  auto res_dy = memset_s(dy_addr, y_tensor_size, 0, y_tensor_size);
  if (res_dx != EOK || res_dy != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', memset failed. Error no of x: " << res_dx
                      << " and y: " << res_dy;
  }
  std::vector<size_t> x_shape(dout_shape.size(), 1);
  std::vector<size_t> y_shape(dout_shape.size(), 1);
  std::vector<size_t> x_cargo(dout_shape.size(), 0);
  std::vector<size_t> y_cargo(dout_shape.size(), 0);
  std::vector<size_t> dout_cargo(dout_shape.size(), 0);

  GetShape(&x_shape, x_shape_, dout_shape);
  GetShape(&y_shape, y_shape_, dout_shape);

  GetCargo(&x_cargo, x_shape, dout_shape);
  GetCargo(&y_cargo, y_shape, dout_shape);
  GetCargo(&dout_cargo, dout_shape, dout_shape);

  MaximumGradRecTask<T>(x_addr, y_addr, dout_addr, dx_addr, dy_addr, 0, 0, 0, 0, x_cargo, y_cargo, dout_cargo, x_shape,
                        y_shape, dout_shape);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, MaximumGrad, MaximumGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
