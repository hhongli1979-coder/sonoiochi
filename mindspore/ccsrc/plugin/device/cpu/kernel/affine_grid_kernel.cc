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

#include "plugin/device/cpu/kernel/affine_grid_kernel.h"
#include <string>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "common/thread_pool.h"
#include <Eigen/Dense>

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
  MS_LOG(ERROR) << ",,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,]";
  MS_EXCEPTION_IF_NULL(kernel_node);
  MS_LOG(ERROR) << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!![";
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kAffineGridInputsNum, kernel_name_);
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kAffineGridOutputsNum, kernel_name_);

  input_dim_sizes = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  output_size_dims = AnfAlgo::GetInputDeviceShape(kernel_node, 1);  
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
  int32_t align_corners = 0;
  MS_LOG(ERROR) << "output_size_dims[0] = " << output_size_dims[0];
  MS_LOG(ERROR) << "input_dim_sizes.end()[0] = " << input_dim_sizes.end()[0];
  MS_LOG(ERROR) << "input_dim_sizes.end()[1] = " << input_dim_sizes.end()[-1]; //3
  MS_LOG(ERROR) << "input_dim_sizes.end()[2] = " << input_dim_sizes.end()[-2]; //2

  if (output_size_dims[0] == 4){
    int32_t N = output_size_data[0];
    int32_t H = output_size_data[2];
    int32_t W = output_size_data[3];
    MS_LOG(ERROR) << "N = " << N;
    MS_LOG(ERROR) << "H = " << H;
    MS_LOG(ERROR) << "W = " << W;
    Eigen::VectorXd vecX, vecY;
    vecX.setZero(H, 1);
    vecY.setZero(W, 1);
    vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
    vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
    double x_ = 1;
    double y_ = 1;
    if (align_corners == 0) {
      x_ = double((H - 1)) / double(H);
      y_ = double((W - 1)) / double(W);
    }
    for (int64_t i = 0; i < H; i++) {
      vecX[i] = vecX[i] * x_;
    }
    for (int64_t i = 0; i < W; i++) {
      vecY[i] = vecY[i] * y_;
    }
    Eigen::MatrixXf all(W * H, 3);
    for (int64_t i = 0; i < W; i++) {
      for (int64_t j = 0; j < H; j++) {
        all(i * W + j, 0) = vecX(j);
        all(i * W + j, 1) = vecY(i);
        all(i * W + j, 2) = 1.0;
      }
    }
    Eigen::MatrixXf theta(3, 2);
    Eigen::MatrixXf result(H * W, 2);
    float result_0 = 0.0;
    float result_1 = 0.0;
    int64_t k_num = 0;
    for (int64_t n = 0; n < N; n++) {
      theta(0, 0) = float(*(data_theta + (n * 6) + 0));
      theta(1, 0) = float(*(data_theta + (n * 6) + 1));
      theta(2, 0) = float(*(data_theta + (n * 6) + 2));
      theta(0, 1) = float(*(data_theta + (n * 6) + 3));
      theta(1, 1) = float(*(data_theta + (n * 6) + 4));
      theta(2, 1) = float(*(data_theta + (n * 6) + 5));
      result = all * theta;
      for (int64_t k = 0; k < H * W; k++) {
        result_0 = result(k, 0);
        result_1 = result(k, 1);
        *(output_y + k_num) = static_cast<T>(result_0);
        *(output_y + k_num + 1) = static_cast<T>(result_1);
        k_num += 2;
      }
    }
  }
  else if(output_size_dims[0] == 5){
    int32_t N = output_size_data[0];
    int32_t D = output_size_data[2];
    int32_t H = output_size_data[3];
    int32_t W = output_size_data[4];
    Eigen::VectorXd vecX, vecY, vecZ;
    vecX.setZero(H, 1);
    vecY.setZero(W, 1);
    vecZ.setZero(D, 1);
    vecX = Eigen::VectorXd::LinSpaced(vecX.size(), -1.0, 1.0);
    vecY = Eigen::VectorXd::LinSpaced(vecY.size(), -1.0, 1.0);
    vecZ = Eigen::VectorXd::LinSpaced(vecZ.size(), -1.0, 1.0);
    double x_ = 1;
    double y_ = 1;
    double z_ = 1;
    if (align_corners == 0) {
      x_ = double((H - 1)) / double(H);
      y_ = double((W - 1)) / double(W);
      z_ = double((D - 1)) / double(D);
    }
    for (int64_t i = 0; i < H; i++) {
      vecX[i] = vecX[i] * x_;
    }
    for (int64_t i = 0; i < W; i++) {
      vecY[i] = vecY[i] * y_;
    }
    for (int64_t i = 0; i < D; i++) {
      vecZ[i] = vecZ[i] * z_;
    }
    Eigen::MatrixXf all1(D * W * H, 4);
    int i_j_k = 0;
    for (int64_t i = 0; i < D; i++) {
      for (int64_t j = 0; j < W; j++) {
        for (int64_t k = 0; k < H; k++) {
          all1(i_j_k, 0) = vecX(k);
          all1(i_j_k, 1) = vecY(j);
          all1(i_j_k, 2) = vecZ(i);
          all1(i_j_k, 3) = 1.0;
          i_j_k += 1;
        }
      }
    }
    Eigen::MatrixXf theta(4, 3);
    Eigen::MatrixXf result(D * H * W, 3);
    float result_0 = 0.0;
    float result_1 = 0.0;
    float result_2 = 0.0;
    int64_t k_num = 0;
    for (int64_t n = 0; n < N; n++) {
      theta(0, 0) = float(*(data_theta + 0 + (n * 12)));
      theta(1, 0) = float(*(data_theta + 1 + (n * 12)));
      theta(2, 0) = float(*(data_theta + 2 + (n * 12)));
      theta(3, 0) = float(*(data_theta + 3 + (n * 12)));
      theta(0, 1) = float(*(data_theta + 4 + (n * 12)));
      theta(1, 1) = float(*(data_theta + 5 + (n * 12)));
      theta(2, 1) = float(*(data_theta + 6 + (n * 12)));
      theta(3, 1) = float(*(data_theta + 7 + (n * 12)));
      theta(0, 2) = float(*(data_theta + 8 + (n * 12)));
      theta(1, 2) = float(*(data_theta + 9 + (n * 12)));
      theta(2, 2) = float(*(data_theta + 10 + (n * 12)));
      theta(3, 2) = float(*(data_theta + 11 + (n * 12)));
      result = all1 * theta;
      for (int64_t k = 0; k < D * H * W; k++) {
        result_0 = result(k, 0);
        result_1 = result(k, 1);
        result_2 = result(k, 2);
        *(output_y + k_num) = static_cast<T>(result_0);
        *(output_y + k_num + 1) = static_cast<T>(result_1);
        *(output_y + k_num + 2) = static_cast<T>(result_2);
        k_num += 3;
      }
    }
  }
//   auto *input_start_addr = reinterpret_cast<T *>(inputs[0]->addr);
//   auto *input_end_addr = reinterpret_cast<T *>(inputs[1]->addr);
//   auto input_start = input_start_addr[0];
//   auto input_end = input_end_addr[0];
//   auto *output_addr = reinterpret_cast<S *>(outputs[0]->addr);
//   double w = (input_end - input_start) / (steps - 1);
//   double q = pow(base, w);
//   double input_start_value = input_start;
//   for (size_t i = 0; i < steps; i++) {
//     double item = pow(base, input_start_value) * pow(q, i);
//     *(output_addr + i) = static_cast<S>(item);
//   }
  return true;
}

}  // namespace kernel
}  // namespace mindspore
