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

#include "plugin/device/cpu/kernel/affine_grid_cpu_kernel.h"
#include <string>
#include <algorithm>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"
#include "kernel/common_utils.h"
#include "mindspore/core/ops/affine_grid.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kAffineGridInputsNum = 2;
constexpr size_t kAffineGridOutputsNum = 1;
constexpr size_t kRowNum12 = 12;
constexpr size_t kRowNum6 = 6;
enum kColNum : size_t {
  kColNum0 = 0,
  kColNum1,
  kColNum2,
  kColNum3,
  kColNum4,
  kColNum5,
  kColNum6,
  kColNum7,
  kColNum8,
  kColNum9,
  kColNum10,
  kColNum11,
  kColNum12
};
}  // namespace
bool AffineGridCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs) {
  MS_LOG(ERROR) << " AffineGridCpuKernelMod::Init ";
  kernel_name_ = base_operator->GetPrim()->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kAffineGridInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kAffineGridOutputsNum, kernel_name_);
  auto affine_grid_ptr = std::dynamic_pointer_cast<ops::AffineGrid>(base_operator);
  MS_ERROR_IF_NULL(affine_grid_ptr);
  align_corners_ = affine_grid_ptr->get_align_corners();
  return MatchKernelFunc(base_operator, inputs, outputs);
}

int AffineGridCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  MS_LOG(ERROR) << " AffineGridCpuKernelMod::Resize input shape: ";
  for (auto input : inputs) {
    MS_LOG(ERROR) << input->GetShapeVector();
  }
  MS_LOG(ERROR) << " AffineGridCpuKernelMod::Resize output shape: ";
  for (auto output : outputs) {
    MS_LOG(ERROR) << output->GetShapeVector();
  }

  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost); ret != KRET_OK) {
    return ret;
  }
  output_size_dims_ = inputs[kIndex1]->GetDeviceShapeAdaptively();
  output_type_ = outputs[kIndex0]->GetDtype();
  return KRET_OK;
}

template <typename T>
void AffineGridCpuKernelMod::LaunchKernel_3D(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
  std::vector<int64_t> out_shape;
  auto data_theta = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(data_theta);
  auto output_size_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(output_size_data);
  auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_y);
  size_t N = static_cast<size_t>(output_size_data[0]);
  size_t H = static_cast<size_t>(output_size_data[2]);
  size_t W = static_cast<size_t>(output_size_data[3]);
  out_shape.push_back(N);
  out_shape.push_back(H);
  out_shape.push_back(W);
  out_shape.push_back(2);
  Eigen::VectorXd vecX, vecY;
  (void)vecX.setZero(static_cast<int64_t>(W), 1);
  (void)vecY.setZero(static_cast<int64_t>(H), 1);
  if (W != 1) {
    vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
  }
  if (H != 1) {
    vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
  }
  if (!align_corners_) {
    double xw = static_cast<double>((W - 1)) / static_cast<double>(W);
    double yh = static_cast<double>((H - 1)) / static_cast<double>(H);
    for (size_t i = 0; i < W; i++) {
      vecX[static_cast<int64_t>(i)] = vecX[static_cast<int64_t>(i)] * xw;
    }
    for (size_t i = 0; i < H; i++) {
      vecY[static_cast<int64_t>(i)] = vecY[static_cast<int64_t>(i)] * yh;
    }
  }
  Eigen::MatrixXf all(W * H, kColNum3);
  int64_t row = 0;
  for (size_t i = 0; i < H; i++) {
    for (size_t j = 0; j < W; j++) {
      all(static_cast<int64_t>(row), 0) = static_cast<double>(vecX(j));
      all(static_cast<int64_t>(row), 1) = static_cast<double>(vecY(i));
      all(static_cast<int64_t>(row), 2) = 1.0;
      row += 1;
    }
  }
  Eigen::MatrixXf theta(3, 2);
  Eigen::MatrixXf result(H * W, 2);
  float result0;
  float result1;
  int64_t k_num = 0;
  for (size_t n = 0; n < N; n++) {
    theta(0, 0) = static_cast<float>(*(data_theta + (n * kRowNum6) + kColNum0));
    theta(1, 0) = static_cast<float>(*(data_theta + (n * kRowNum6) + kColNum1));
    theta(2, 0) = static_cast<float>(*(data_theta + (n * kRowNum6) + kColNum2));
    theta(0, 1) = static_cast<float>(*(data_theta + (n * kRowNum6) + kColNum3));
    theta(1, 1) = static_cast<float>(*(data_theta + (n * kRowNum6) + kColNum4));
    theta(2, 1) = static_cast<float>(*(data_theta + (n * kRowNum6) + kColNum5));
    result = all * theta;
    for (size_t k = 0; k < H * W; k++) {
      result0 = result(static_cast<int64_t>(k), 0);
      result1 = result(static_cast<int64_t>(k), 1);
      *(output_y + k_num) = static_cast<T>(result0);
      *(output_y + k_num + 1) = static_cast<T>(result1);
      k_num += 2;
    }
  }
}

template <typename T>
void AffineGridCpuKernelMod::LaunchKernel_4D(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
  std::vector<int64_t> out_shape;
  auto data_theta = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(data_theta);
  auto output_size_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(output_size_data);
  auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_y);
  size_t N = static_cast<size_t>(output_size_data[0]);
  size_t D = static_cast<size_t>(output_size_data[2]);
  size_t H = static_cast<size_t>(output_size_data[3]);
  size_t W = static_cast<size_t>(output_size_data[4]);
  out_shape.push_back(N);
  out_shape.push_back(D);
  out_shape.push_back(H);
  out_shape.push_back(W);
  out_shape.push_back(3);
  Eigen::VectorXd vecX, vecY, vecZ;
  (void)vecX.setZero(static_cast<int64_t>(W), 1);
  (void)vecY.setZero(static_cast<int64_t>(H), 1);
  (void)vecZ.setZero(static_cast<int64_t>(D), 1);
  if (W != 1) {
    vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
  }
  if (H != 1) {
    vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
  }
  if (D != 1) {
    vecZ = Eigen::VectorXd::LinSpaced(vecZ.size(), -1.0, 1.0);
  }
  if (!align_corners_) {
    double xw = static_cast<double>((W - 1)) / static_cast<double>(W);
    double yh = static_cast<double>((H - 1)) / static_cast<double>(H);
    double zd = static_cast<double>((D - 1)) / static_cast<double>(D);
    for (size_t i = 0; i < W; i++) {
      vecX[static_cast<int64_t>(i)] = vecX[static_cast<int64_t>(i)] * xw;
    }
    for (size_t i = 0; i < H; i++) {
      vecY[static_cast<int64_t>(i)] = vecY[static_cast<int64_t>(i)] * yh;
    }
    for (size_t i = 0; i < D; i++) {
      vecZ[static_cast<int64_t>(i)] = vecZ[static_cast<int64_t>(i)] * zd;
    }
  }
  Eigen::MatrixXf all1(D * H * W, kColNum4);
  int row = 0;
  for (size_t i = 0; i < D; i++) {
    for (size_t j = 0; j < H; j++) {
      for (size_t k = 0; k < W; k++) {
        all1(static_cast<int64_t>(row), 0) = static_cast<double>(vecX(k));
        all1(static_cast<int64_t>(row), 1) = static_cast<double>(vecY(j));
        all1(static_cast<int64_t>(row), 2) = static_cast<double>(vecZ(i));
        all1(static_cast<int64_t>(row), 3) = 1.0;
        row += 1;
      }
    }
  }
  Eigen::MatrixXf theta(4, 3);
  Eigen::MatrixXf result(D * H * W, 3);
  float result0;
  float result1;
  float result2;
  int64_t k_num = 0;
  for (size_t n = 0; n < N; n++) {
    theta(0, 0) = static_cast<float>(*(data_theta + kColNum0 + (n * kRowNum12)));
    theta(1, 0) = static_cast<float>(*(data_theta + kColNum1 + (n * kRowNum12)));
    theta(2, 0) = static_cast<float>(*(data_theta + kColNum2 + (n * kRowNum12)));
    theta(3, 0) = static_cast<float>(*(data_theta + kColNum3 + (n * kRowNum12)));
    theta(0, 1) = static_cast<float>(*(data_theta + kColNum4 + (n * kRowNum12)));
    theta(1, 1) = static_cast<float>(*(data_theta + kColNum5 + (n * kRowNum12)));
    theta(2, 1) = static_cast<float>(*(data_theta + kColNum6 + (n * kRowNum12)));
    theta(3, 1) = static_cast<float>(*(data_theta + kColNum7 + (n * kRowNum12)));
    theta(0, 2) = static_cast<float>(*(data_theta + kColNum8 + (n * kRowNum12)));
    theta(1, 2) = static_cast<float>(*(data_theta + kColNum9 + (n * kRowNum12)));
    theta(2, 2) = static_cast<float>(*(data_theta + kColNum10 + (n * kRowNum12)));
    theta(3, 2) = static_cast<float>(*(data_theta + kColNum11 + (n * kRowNum12)));
    result = all1 * theta;
    for (size_t k = 0; k < D * H * W; k++) {
      result0 = result(static_cast<int64_t>(k), 0);
      result1 = result(static_cast<int64_t>(k), 1);
      result2 = result(static_cast<int64_t>(k), 2);
      *(output_y + k_num) = static_cast<T>(result0);
      *(output_y + k_num + kColNum1) = static_cast<T>(result1);
      *(output_y + k_num + kColNum2) = static_cast<T>(result2);
      k_num += 3;
    }
  }
}

template <typename T>
bool AffineGridCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                          const std::vector<kernel::AddressPtr> &,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  MS_LOG(ERROR) << " AffineGridCpuKernelMod::LaunchKernel ";
  if (output_size_dims_[0] == kDim4) {
    LaunchKernel_3D<T>(inputs, outputs);
  } else if (output_size_dims_[0] == kDim5) {
    LaunchKernel_4D<T>(inputs, outputs);
  }
  return true;
}

const std::vector<std::pair<KernelAttr, AffineGridCpuKernelMod::KernelRunFunc>> &AffineGridCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, AffineGridCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
     &AffineGridCpuKernelMod::LaunchKernel<float>},
  };
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, AffineGrid, AffineGridCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
