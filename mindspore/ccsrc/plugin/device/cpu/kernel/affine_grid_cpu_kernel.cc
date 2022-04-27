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

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kAffineGridInputsNum = 2;
constexpr size_t kAffineGridOutputsNum = 1;
constexpr size_t kNum0 = 0;
constexpr size_t kNum1 = 1;
constexpr size_t kNum2 = 2;
constexpr size_t kNum3 = 3;
constexpr size_t kNum4 = 4;
constexpr size_t kNum5 = 5;
constexpr size_t kNum6 = 6;
constexpr size_t kNum7 = 7;
constexpr size_t kNum8 = 8;
constexpr size_t kNum9 = 9;
constexpr size_t kNum10 = 10;
constexpr size_t kNum11 = 11;
constexpr size_t kNum12 = 12;
}  // namespace
void AffineGridCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kAffineGridInputsNum, kernel_name_);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kAffineGridOutputsNum, kernel_name_);
  output_size_dims_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  output_type_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  align_corners_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "align_corners");
  cnode_ptr_ = kernel_node;
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "For AffineGrid, this kernel data type: " << kernel_attr << " is not support.";
  }
  kernel_func_ = func_list_[index].second;
}

template <typename T>
void AffineGridCpuKernelMod::LaunchKernel_3D(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
  std::vector<size_t> out_shape;
  auto data_theta = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(data_theta);
  auto output_size_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(output_size_data);
  auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_y);
  size_t N = output_size_data[kNum0];
  size_t H = output_size_data[kNum2];
  size_t W = output_size_data[kNum3];
  out_shape.push_back(N);
  out_shape.push_back(H);
  out_shape.push_back(W);
  out_shape.push_back(kNum2);
  Eigen::VectorXd vecX, vecY;
  vecX.setZero(W, 1);
  vecY.setZero(H, 1);
  vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
  vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
  if (!align_corners_) {
    double xw = static_cast<double>((W - 1)) / static_cast<double>(W);
    double yh = static_cast<double>((H - 1)) / static_cast<double>(H);
    for (size_t i = 0; i < W; i++) {
      vecX[i] = vecX[i] * xw;
    }
    for (size_t i = 0; i < H; i++) {
      vecY[i] = vecY[i] * yh;
    }
  }
  Eigen::MatrixXf all(W * H, kNum3);
  int64_t col = 0;
  for (size_t i = 0; i < H; i++) {
    for (size_t j = 0; j < W; j++) {
      all(col, kNum0) = vecX(j);
      all(col, kNum1) = vecY(i);
      all(col, kNum2) = 1.0;
      col += 1;
    }
  }
  Eigen::MatrixXf theta(kNum3, kNum2);
  Eigen::MatrixXf result(H * W, kNum2);
  float result0;
  float result1;
  int64_t k_num = 0;
  for (size_t n = 0; n < N; n++) {
    theta(kNum0, kNum0) = static_cast<float>(*(data_theta + (n * kNum6) + kNum0));
    theta(kNum1, kNum0) = static_cast<float>(*(data_theta + (n * kNum6) + kNum1));
    theta(kNum2, kNum0) = static_cast<float>(*(data_theta + (n * kNum6) + kNum2));
    theta(kNum0, kNum1) = static_cast<float>(*(data_theta + (n * kNum6) + kNum3));
    theta(kNum1, kNum1) = static_cast<float>(*(data_theta + (n * kNum6) + kNum4));
    theta(kNum2, kNum1) = static_cast<float>(*(data_theta + (n * kNum6) + kNum5));
    result = all * theta;
    for (size_t k = 0; k < H * W; k++) {
      result0 = result(k, kNum0);
      result1 = result(k, kNum1);
      *(output_y + k_num) = static_cast<T>(result0);
      *(output_y + k_num + 1) = static_cast<T>(result1);
      k_num += kNum2;
    }
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
}

template <typename T>
void AffineGridCpuKernelMod::LaunchKernel_4D(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
  std::vector<size_t> out_shape;
  auto data_theta = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(data_theta);
  auto output_size_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(output_size_data);
  auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_y);
  size_t N = output_size_data[kNum0];
  size_t D = output_size_data[kNum2];
  size_t H = output_size_data[kNum3];
  size_t W = output_size_data[kNum4];
  out_shape.push_back(N);
  out_shape.push_back(D);
  out_shape.push_back(H);
  out_shape.push_back(W);
  out_shape.push_back(kNum3);
  Eigen::VectorXd vecX, vecY, vecZ;
  vecX.setZero(W, 1);
  vecY.setZero(H, 1);
  vecZ.setZero(D, 1);
  vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
  vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
  vecZ = Eigen::VectorXd::LinSpaced(vecZ.size(), -1.0, 1.0);
  if (!align_corners_) {
    double xw = static_cast<double>((W - 1)) / static_cast<double>(W);
    double yh = static_cast<double>((H - 1)) / static_cast<double>(H);
    double zd = static_cast<double>((D - 1)) / static_cast<double>(D);
    for (size_t i = 0; i < W; i++) {
      vecX[i] = vecX[i] * xw;
    }
    for (size_t i = 0; i < H; i++) {
      vecY[i] = vecY[i] * yh;
    }
    for (size_t i = 0; i < D; i++) {
      vecZ[i] = vecZ[i] * zd;
    }
  }
  Eigen::MatrixXf all1(D * H * W, kNum4);
  int i_j_k = 0;
  for (size_t i = 0; i < D; i++) {
    for (size_t j = 0; j < H; j++) {
      for (size_t k = 0; k < W; k++) {
        all1(i_j_k, kNum0) = vecX(k);
        all1(i_j_k, kNum1) = vecY(j);
        all1(i_j_k, kNum2) = vecZ(i);
        all1(i_j_k, kNum3) = 1.0;
        i_j_k += 1;
      }
    }
  }
  Eigen::MatrixXf theta(kNum4, kNum3);
  Eigen::MatrixXf result(D * H * W, kNum3);
  float result0;
  float result1;
  float result2;
  int64_t k_num = 0;
  for (size_t n = 0; n < N; n++) {
    theta(kNum0, kNum0) = static_cast<float>(*(data_theta + kNum0 + (n * kNum12)));
    theta(kNum1, kNum0) = static_cast<float>(*(data_theta + kNum1 + (n * kNum12)));
    theta(kNum2, kNum0) = static_cast<float>(*(data_theta + kNum2 + (n * kNum12)));
    theta(kNum3, kNum0) = static_cast<float>(*(data_theta + kNum3 + (n * kNum12)));
    theta(kNum0, kNum1) = static_cast<float>(*(data_theta + kNum4 + (n * kNum12)));
    theta(kNum1, kNum1) = static_cast<float>(*(data_theta + kNum5 + (n * kNum12)));
    theta(kNum2, kNum1) = static_cast<float>(*(data_theta + kNum6 + (n * kNum12)));
    theta(kNum3, kNum1) = static_cast<float>(*(data_theta + kNum7 + (n * kNum12)));
    theta(kNum0, kNum2) = static_cast<float>(*(data_theta + kNum8 + (n * kNum12)));
    theta(kNum1, kNum2) = static_cast<float>(*(data_theta + kNum9 + (n * kNum12)));
    theta(kNum2, kNum2) = static_cast<float>(*(data_theta + kNum10 + (n * kNum12)));
    theta(kNum3, kNum2) = static_cast<float>(*(data_theta + kNum11 + (n * kNum12)));
    result = all1 * theta;
    for (size_t k = 0; k < D * H * W; k++) {
      result0 = result(k, kNum0);
      result1 = result(k, kNum1);
      result2 = result(k, kNum2);
      *(output_y + k_num) = static_cast<T>(result0);
      *(output_y + k_num + kNum1) = static_cast<T>(result1);
      *(output_y + k_num + kNum2) = static_cast<T>(result2);
      k_num += kNum3;
    }
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
}

template <typename T>
bool AffineGridCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                          const std::vector<kernel::AddressPtr> &,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  if (output_size_dims_[0] == kNum4) {
    LaunchKernel_3D<T>(inputs, outputs);
  } else if (output_size_dims_[0] == kNum5) {
    LaunchKernel_4D<T>(inputs, outputs);
  }
  return true;
}

std::vector<std::pair<KernelAttr, AffineGridCpuKernelMod::AffineGridFunc>> AffineGridCpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
   &AffineGridCpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
   &AffineGridCpuKernelMod::LaunchKernel<float16>}};

std::vector<KernelAttr> AffineGridCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                 [](const std::pair<KernelAttr, AffineGridFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, AffineGrid, AffineGridCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
