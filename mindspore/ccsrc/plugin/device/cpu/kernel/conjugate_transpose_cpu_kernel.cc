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

#include "plugin/device/cpu/kernel/conjugate_transpose_cpu_kernel.h"
#include <algorithm>
#include <complex>
#include <cstdint>
#include <functional>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <vector>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "base/float16.h"
#include "mindapi/base/type_id.h"
#include "utils/log_adapter.h"
#include "utils/ms_utils.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace {

constexpr size_t kConjugateTransposeInputsNum = 2;
constexpr size_t kConjugateTransposeOutputsNum = 1;

constexpr int64_t dim_2 = 2;
constexpr int64_t dim_3 = 3;
constexpr int64_t dim_4 = 4;
constexpr int64_t dim_5 = 5;
constexpr int64_t dim_6 = 6;
constexpr int64_t dim_7 = 7;

}  // namespace

namespace mindspore {
namespace kernel {

template <typename T>
void ConjugateTransposeCpuKernelMod::ConjComplexFunc(const T *input, T *output, size_t start, size_t end) {
  for (size_t i = start; i < end; i++) {
    output[i] = std::conj(input[i]);
  }
}

bool ConjugateTransposeCpuKernelMod::ConjugateTransposeParamCheck() {
  if (perm_shape_.size() != 1) {
    // expected perm_ to be 1-D tensors
    return false;
  }

  // check elements, Expected the size of perm_ to be

  if (perm_dtype_ != kNumberTypeInt32 && perm_dtype_ != kNumberTypeInt64) {
    // perm_ must be either int32 or int64,
    return false;
  }

  if (input_shape_.size() <= 1) {
    // Expected the dimension of x to be greater than 1-D
    return false;
  }

  return true;
}

void ConjugateTransposeCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  perm_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  perm_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kConjugateTransposeInputsNum, kernel_name_);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kConjugateTransposeOutputsNum, kernel_name_);
  input_size_ = std::accumulate(input_shape_.begin(), input_shape_.end(), 1, std::multiplies<size_t>());
}

bool ConjugateTransposeCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                            const std::vector<AddressPtr> &outputs) {
  // get perm_ value
  if (perm_dtype_ == kNumberTypeInt32) {
    auto perm_data = static_cast<int32_t *>(inputs[1]->addr);
    auto n_data = inputs[1]->size / sizeof(int32_t);
    for (int i = 0; i < n_data; ++i) {
      perm_.push_back(*(perm_data + i));
    }
  } else if (perm_dtype_ == kNumberTypeInt64) {
    auto perm_data = static_cast<int64_t *>(inputs[1]->addr);
    auto n_data = inputs[1]->size / sizeof(int64_t);
    for (int i = 0; i < n_data; ++i) {
      perm_.push_back(*(perm_data + i));
    }
  }

  bool ret = true;
  if (input_dtype_ == kNumberTypeComplex64) {
    ret = LaunchComplexKernel<std::complex<float>>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeComplex128) {
    ret = LaunchComplexKernel<std::complex<double>>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeFloat16) {
    ret = LaunchRealKernel<Eigen::half>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeFloat32) {
    ret = LaunchRealKernel<float>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeFloat64) {
    ret = LaunchRealKernel<double>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeBool) {
    ret = LaunchRealKernel<bool>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeInt8) {
    ret = LaunchRealKernel<std::int8_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeInt16) {
    ret = LaunchRealKernel<std::int16_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeInt32) {
    ret = LaunchRealKernel<std::int32_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeInt64) {
    ret = LaunchRealKernel<std::int64_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeUInt8) {
    ret = LaunchRealKernel<std::uint8_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeUInt16) {
    ret = LaunchRealKernel<std::uint16_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeUInt32) {
    ret = LaunchRealKernel<std::uint32_t>(inputs, outputs);
  } else if (input_dtype_ == kNumberTypeUInt64) {
    ret = LaunchRealKernel<std::uint64_t>(inputs, outputs);
  } else {
    ret = false;
    MS_EXCEPTION(TypeError) << "Unsupported input data type for operator [" << kernel_name_
                            << "]: " << TypeIdToType(input_dtype_)->ToString();
  }
  return ret;
}

template <typename T>
bool ConjugateTransposeCpuKernelMod::LaunchComplexKernel(const std::vector<AddressPtr> &inputs,
                                                         const std::vector<AddressPtr> &outputs) {
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);

  auto end = inputs[0]->size / sizeof(T);
  auto task = std::bind(ConjComplexFunc<T>, input, input, 0, end);
  ParallelLaunchAutoSearch(task, input_size_, this, &parallel_search_info_);

  int64_t input_dims = input_shape_.size();
  switch (input_dims) {
    case dim_2: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_2, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_2D;
      Eigen_Tensor_2D input_2D(input, input_shape_.at(0), input_shape_.at(1));
      Eigen_Tensor_2D output_2D(output, output_shape_.at(0), output_shape_.at(1));
      Eigen::array<Eigen::DenseIndex, dim_2> perm_2D;
      for (size_t i = 0; i < dim_2; ++i) {
        perm_2D[i] = perm_.at(i);
      }
      output_2D = input_2D.shuffle(perm_2D);
      break;
    }
    case dim_3: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_3, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_3D;
      Eigen_Tensor_3D input_3D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2));
      Eigen_Tensor_3D output_3D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2));
      Eigen::array<Eigen::DenseIndex, dim_3> perm_3D;
      for (size_t i = 0; i < dim_3; ++i) {
        perm_3D[i] = perm_.at(i);
      }
      output_3D = input_3D.shuffle(perm_3D);
      break;
    }
    case dim_4: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_4, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_4D;
      Eigen_Tensor_4D input_4D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3));
      Eigen_Tensor_4D output_4D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3));
      Eigen::array<Eigen::DenseIndex, dim_4> perm_4D;
      for (size_t i = 0; i < dim_4; ++i) {
        perm_4D[i] = perm_.at(i);
      }
      output_4D = input_4D.shuffle(perm_4D);
      break;
    }
    case dim_5: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_5, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_5D;
      Eigen_Tensor_5D input_5D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3), input_shape_.at(dim_4));
      Eigen_Tensor_5D output_5D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3), output_shape_.at(dim_4));
      Eigen::array<Eigen::DenseIndex, dim_5> perm_5D;
      for (size_t i = 0; i < dim_5; ++i) {
        perm_5D[i] = perm_.at(i);
      }
      output_5D = input_5D.shuffle(perm_5D);
      break;
    }
    case dim_6: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_6, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_6D;
      Eigen_Tensor_6D input_6D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3), input_shape_.at(dim_4), input_shape_.at(dim_5));
      Eigen_Tensor_6D output_6D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3), output_shape_.at(dim_4), output_shape_.at(dim_5));
      Eigen::array<Eigen::DenseIndex, dim_6> perm_6D;
      for (size_t i = 0; i < dim_6; ++i) {
        perm_6D[i] = perm_.at(i);
      }
      output_6D = input_6D.shuffle(perm_6D);
      break;
    }
    case dim_7: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_7, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_7D;
      Eigen_Tensor_7D input_7D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3), input_shape_.at(dim_4), input_shape_.at(dim_5),
                               input_shape_.at(dim_6));
      Eigen_Tensor_7D output_7D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3), output_shape_.at(dim_4), output_shape_.at(dim_5),
                                output_shape_.at(dim_6));
      Eigen::array<Eigen::DenseIndex, dim_7> perm_7D;
      for (size_t i = 0; i < dim_7; ++i) {
        perm_7D[i] = perm_.at(i);
      }
      output_7D = input_7D.shuffle(perm_7D);
      break;
    }
    default:
      MS_EXCEPTION(NotSupportError) << "Unhandled input dimensions: " << input_dims;
      return false;
  }

  return true;
}

template <typename T>
bool ConjugateTransposeCpuKernelMod::LaunchRealKernel(const std::vector<AddressPtr> &inputs,
                                                      const std::vector<AddressPtr> &outputs) {
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);

  int64_t input_dims = input_shape_.size();
  switch (input_dims) {
    case dim_2: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_2, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_2D;
      Eigen_Tensor_2D input_2D(input, input_shape_.at(0), input_shape_.at(1));
      Eigen_Tensor_2D output_2D(output, output_shape_.at(0), output_shape_.at(1));
      Eigen::array<Eigen::DenseIndex, dim_2> perm_2D;
      for (size_t i = 0; i < dim_2; ++i) {
        perm_2D[i] = perm_.at(i);
      }
      output_2D = input_2D.shuffle(perm_2D);
      break;
    }
    case dim_3: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_3, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_3D;
      Eigen_Tensor_3D input_3D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2));
      Eigen_Tensor_3D output_3D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2));
      Eigen::array<Eigen::DenseIndex, dim_3> perm_3D;
      for (size_t i = 0; i < dim_3; ++i) {
        perm_3D[i] = perm_.at(i);
      }
      output_3D = input_3D.shuffle(perm_3D);
      break;
    }
    case dim_4: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_4, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_4D;
      Eigen_Tensor_4D input_4D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3));
      Eigen_Tensor_4D output_4D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3));
      Eigen::array<Eigen::DenseIndex, dim_4> perm_4D;
      for (size_t i = 0; i < dim_4; ++i) {
        perm_4D[i] = perm_.at(i);
      }
      output_4D = input_4D.shuffle(perm_4D);
      break;
    }
    case dim_5: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_5, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_5D;
      Eigen_Tensor_5D input_5D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3), input_shape_.at(dim_4));
      Eigen_Tensor_5D output_5D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3), output_shape_.at(dim_4));
      Eigen::array<Eigen::DenseIndex, dim_5> perm_5D;
      for (size_t i = 0; i < dim_5; ++i) {
        perm_5D[i] = perm_.at(i);
      }
      output_5D = input_5D.shuffle(perm_5D);
      break;
    }
    case dim_6: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_6, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_6D;
      Eigen_Tensor_6D input_6D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3), input_shape_.at(dim_4), input_shape_.at(dim_5));
      Eigen_Tensor_6D output_6D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3), output_shape_.at(dim_4), output_shape_.at(dim_5));
      Eigen::array<Eigen::DenseIndex, dim_6> perm_6D;
      for (size_t i = 0; i < dim_6; ++i) {
        perm_6D[i] = perm_.at(i);
      }
      output_6D = input_6D.shuffle(perm_6D);
      break;
    }
    case dim_7: {
      typedef Eigen::TensorMap<Eigen::Tensor<T, dim_7, Eigen::RowMajor>, Eigen::Aligned> Eigen_Tensor_7D;
      Eigen_Tensor_7D input_7D(input, input_shape_.at(0), input_shape_.at(1), input_shape_.at(dim_2),
                               input_shape_.at(dim_3), input_shape_.at(dim_4), input_shape_.at(dim_5),
                               input_shape_.at(dim_6));
      Eigen_Tensor_7D output_7D(output, output_shape_.at(0), output_shape_.at(1), output_shape_.at(dim_2),
                                output_shape_.at(dim_3), output_shape_.at(dim_4), output_shape_.at(dim_5),
                                output_shape_.at(dim_6));
      Eigen::array<Eigen::DenseIndex, dim_7> perm_7D;
      for (size_t i = 0; i < dim_7; ++i) {
        perm_7D[i] = perm_.at(i);
      }
      output_7D = input_7D.shuffle(perm_7D);
      break;
    }
    default:
      MS_EXCEPTION(NotSupportError) << "Unhandled input dimensions: " << input_dims;
      return false;
  }

  return true;
}

std::vector<KernelAttr> ConjugateTransposeCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
    KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
    KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
    KernelAttr().AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),
    KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
    KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
    KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
    KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
    KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
    KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ConjugateTranspose, ConjugateTransposeCpuKernelMod);

}  // namespace kernel
}  // namespace mindspore