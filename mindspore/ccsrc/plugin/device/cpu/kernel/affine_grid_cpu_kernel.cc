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
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "common/thread_pool.h"
#include "utils/ms_utils.h"
#include "kernel/common_utils.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kAffineGridInputsNum = 2;
constexpr size_t kAffineGridOutputsNum = 1;
}  // namespace

template <typename T>
void AffineGridCpuKernelMod<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kAffineGridInputsNum, kernel_name_);
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kAffineGridOutputsNum, kernel_name_);
  output_size_dims_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  output_type_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  align_corners_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "align_corners");
  cnode_ptr_ = kernel_node;
}

template <typename T>
bool AffineGridCpuKernelMod<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  auto data_theta = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(data_theta);
  auto output_size_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(output_size_data);
  auto output_y = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_y);
  std::vector<size_t> out_shape;
  unsigned int len_output_3d = 4;
  unsigned int len_output_4d = 5;
  if (output_size_dims_[0] == len_output_3d) {
    int32_t N = output_size_data[0];
    int32_t H = output_size_data[2];
    int32_t W = output_size_data[3];
    unsigned int last_dim = 2;
    out_shape.push_back(N);
    out_shape.push_back(H);
    out_shape.push_back(W);
    out_shape.push_back(last_dim);
    Eigen::VectorXd vecX, vecY;
    vecX.setZero(W, 1);
    vecY.setZero(H, 1);
    vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
    vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
    if (!align_corners_) {
      double xw = static_cast<double>((W - 1)) / static_cast<double>(W);
      double yh = static_cast<double>((H - 1)) / static_cast<double>(H);
      for (int64_t i = 0; i < W; i++) {
        vecX[i] = vecX[i] * xw;
      }
      for (int64_t i = 0; i < H; i++) {
        vecY[i] = vecY[i] * yh;
      }
    }
    unsigned int all_last = 3;
    unsigned int all_zero = 0;
    unsigned int all_one = 1;
    unsigned int all_two = 2;
    Eigen::MatrixXf all(W * H, all_last);
    int64_t col = 0;
    for (int64_t i = 0; i < H; i++) {
      for (int64_t j = 0; j < W; j++) {
        all(col, all_zero) = vecX(j);
        all(col, all_one) = vecY(i);
        all(col, all_two) = 1.0;
        col += 1;
      }
    }
    unsigned int theta_one = 3;
    unsigned int theta_two = 2;
    unsigned int result_last = 2;
    unsigned int inter_num = 6;
    unsigned int inter_num0 = 0;
    unsigned int inter_num1 = 1;
    unsigned int inter_num2 = 2;
    unsigned int inter_num3 = 3;
    unsigned int inter_num4 = 4;
    unsigned int inter_num5 = 5;
    unsigned int k_num_inter = 2;
    unsigned int theta0 = 0;
    unsigned int theta1 = 1;
    unsigned int theta2 = 2;
    Eigen::MatrixXf theta(theta_one, theta_two);
    Eigen::MatrixXf result(H * W, result_last);
    float result0;
    float result1;
    int64_t k_num = 0;
    for (int64_t n = 0; n < N; n++) {
      theta(theta0, theta0) = static_cast<float>(*(data_theta + (n * inter_num) + inter_num0));
      theta(theta1, theta0) = static_cast<float>(*(data_theta + (n * inter_num) + inter_num1));
      theta(theta2, theta0) = static_cast<float>(*(data_theta + (n * inter_num) + inter_num2));
      theta(theta0, theta1) = static_cast<float>(*(data_theta + (n * inter_num) + inter_num3));
      theta(theta1, theta1) = static_cast<float>(*(data_theta + (n * inter_num) + inter_num4));
      theta(theta2, theta1) = static_cast<float>(*(data_theta + (n * inter_num) + inter_num5));
      result = all * theta;
      unsigned int result_num0 = 0;
      unsigned int result_num1 = 1;
      for (int64_t k = 0; k < H * W; k++) {
        result0 = result(k, result_num0);
        result1 = result(k, result_num1);
        *(output_y + k_num) = static_cast<T>(result0);
        *(output_y + k_num + 1) = static_cast<T>(result1);
        k_num += k_num_inter;
      }
    }
  } else if (output_size_dims_[0] == len_output_4d) {
    int32_t N = output_size_data[0];
    int32_t D = output_size_data[2];
    int32_t H = output_size_data[3];
    int32_t W = output_size_data[4];
    unsigned int last_dim = 3;
    out_shape.push_back(N);
    out_shape.push_back(D);
    out_shape.push_back(H);
    out_shape.push_back(W);
    out_shape.push_back(last_dim);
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
      for (int64_t i = 0; i < W; i++) {
        vecX[i] = vecX[i] * xw;
      }
      for (int64_t i = 0; i < H; i++) {
        vecY[i] = vecY[i] * yh;
      }
      for (int64_t i = 0; i < D; i++) {
        vecZ[i] = vecZ[i] * zd;
      }
    }
    unsigned int all1_last = 4;
    Eigen::MatrixXf all1(D * H * W, all1_last);
    int i_j_k = 0;
    unsigned int all_zero = 0;
    unsigned int all_one = 1;
    unsigned int all_two = 2;
    unsigned int all_thr = 3;
    for (int64_t i = 0; i < D; i++) {
      for (int64_t j = 0; j < H; j++) {
        for (int64_t k = 0; k < W; k++) {
          all1(i_j_k, all_zero) = vecX(k);
          all1(i_j_k, all_one) = vecY(j);
          all1(i_j_k, all_two) = vecZ(i);
          all1(i_j_k, all_thr) = 1.0;
          i_j_k += 1;
        }
      }
    }
    unsigned int theta_one = 4;
    unsigned int theta_two = 3;
    unsigned int result_two = 3;
    Eigen::MatrixXf theta(theta_one, theta_two);
    Eigen::MatrixXf result(D * H * W, result_two);
    float result0;
    float result1;
    float result2;
    int64_t k_num = 0;
    unsigned int inter_num = 12;
    unsigned int inter_num0 = 0;
    unsigned int inter_num1 = 1;
    unsigned int inter_num2 = 2;
    unsigned int inter_num3 = 3;
    unsigned int inter_num4 = 4;
    unsigned int inter_num5 = 5;
    unsigned int inter_num6 = 6;
    unsigned int inter_num7 = 7;
    unsigned int inter_num8 = 8;
    unsigned int inter_num9 = 9;
    unsigned int inter_num10 = 10;
    unsigned int inter_num11 = 11;
    unsigned int theta0 = 0;
    unsigned int theta1 = 1;
    unsigned int theta2 = 2;
    unsigned int theta3 = 3;
    for (int64_t n = 0; n < N; n++) {
      theta(theta0, theta0) = static_cast<float>(*(data_theta + inter_num0 + (n * inter_num)));
      theta(theta1, theta0) = static_cast<float>(*(data_theta + inter_num1 + (n * inter_num)));
      theta(theta2, theta0) = static_cast<float>(*(data_theta + inter_num2 + (n * inter_num)));
      theta(theta3, theta0) = static_cast<float>(*(data_theta + inter_num3 + (n * inter_num)));
      theta(theta0, theta1) = static_cast<float>(*(data_theta + inter_num4 + (n * inter_num)));
      theta(theta1, theta1) = static_cast<float>(*(data_theta + inter_num5 + (n * inter_num)));
      theta(theta2, theta1) = static_cast<float>(*(data_theta + inter_num6 + (n * inter_num)));
      theta(theta3, theta1) = static_cast<float>(*(data_theta + inter_num7 + (n * inter_num)));
      theta(theta0, theta2) = static_cast<float>(*(data_theta + inter_num8 + (n * inter_num)));
      theta(theta1, theta2) = static_cast<float>(*(data_theta + inter_num9 + (n * inter_num)));
      theta(theta2, theta2) = static_cast<float>(*(data_theta + inter_num10 + (n * inter_num)));
      theta(theta3, theta2) = static_cast<float>(*(data_theta + inter_num11 + (n * inter_num)));
      result = all1 * theta;
      unsigned int result_num0 = 0;
      unsigned int result_num1 = 1;
      unsigned int result_num2 = 2;
      unsigned int k_num_inter = 3;
      for (int64_t k = 0; k < D * H * W; k++) {
        result0 = result(k, result_num0);
        result1 = result(k, result_num1);
        result2 = result(k, result_num2);
        *(output_y + k_num) = static_cast<T>(result0);
        *(output_y + k_num + result_num1) = static_cast<T>(result1);
        *(output_y + k_num + result_num2) = static_cast<T>(result2);
        k_num += k_num_inter;
      }
    }
  }
  AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
  return true;
}
}  // namespace kernel
}  // namespace mindspore
