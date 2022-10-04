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

#include "plugin/device/cpu/kernel/eigen/matrix_square_root_cpu_kernel.h"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/MatrixFunctions>
#include <algorithm>
#include <iostream>
#include <map>

namespace mindspore {
namespace kernel {
namespace{
constexpr auto kInputNum = 1;
constexpr auto kOutputNum = 1;
constexpr bool kMatrixSquareRootComputeOk = true;
constexpr bool kMatrixSquareRootComputeFailed = false;

template<typename InputIt, typename T>
T GetNumElements(InputIt first, InputIt last, T init) {
  for (; first != last; ++first) {
    init = std::move(init) * (*first);
  }
  return init;
}
} // namespace

template <typename T>
void MatrixSquareRootCpuKernelMod::R2SquareRoot(const T *r, T *t) {
  T theta = 0.5 * (*(r) + *(r + 3));
  T mu = 0.5 * sqrt(-((r[0] - r[3]) * (r[0] - r[3]) + 4. * r[1] * r[2]));
  T alpha;
  if (theta > 0) {
    alpha = sqrt((theta + sqrt(theta * theta + mu * mu)) * 0.5);
  } else {
    alpha = mu / sqrt(2 * (-theta + sqrt(theta * theta + mu * mu)));
  }
  *(t) = alpha + (*(r) - *(r + 3)) / (4. * alpha);
  *(t + 1) = *(r + 1) / (2. * alpha);
  *(t + 2) = *(r + 2) / (2. * alpha);
  *(t + 3) = alpha - (*(r) - *(r + 3)) / (4. * alpha);
}

template <typename T>
void MatrixSquareRootCpuKernelMod::LinearSolve21(const T *tii, const T *tjj,
                                              T *tij, const T *rhs,
                                              const bool& trans) {
  T dete = 1. / ((tii[0] + tjj[0]) * (tii[3] + tjj[0]) - (tii[1] * tii[2]));
  if (trans) {
    *(tij) = ((tii[3] + tjj[0]) * rhs[0] - tii[1] * rhs[1]) * dete;
    *(tij + 1) = ((tii[0] + tjj[0]) * rhs[1] - tii[2] * rhs[0]) * dete;
  } else {
    *(tij) = ((tii[3] + tjj[0]) * rhs[0] - tii[2] * rhs[1]) * dete;
    *(tij + 1) = ((tii[0] + tjj[0]) * rhs[1] - tii[1] * rhs[0]) * dete;
  }
};

template <typename T>
void MatrixSquareRootCpuKernelMod::LinearSolve22(const T *tii, const T *tjj,
                                              T *tij, const T *rhs) {
  Eigen::Matrix<T, 4, 4, Eigen::ColMajor> a;
  Eigen::Matrix<T, 4, 1, Eigen::ColMajor> b(rhs);
  Eigen::Matrix<T, 4, 1, Eigen::ColMajor> x;
  Eigen::Matrix<T, 2, 2, Eigen::ColMajor> eigentii(tii);
  a.block(0, 0, 2, 2) =
      eigentii + *(tjj)*Eigen::Matrix<T, 2, 2, Eigen::ColMajor>::Identity(2, 2);
  a.block(0, 2, 2, 2) =
      *(tjj + 1) * Eigen::Matrix<T, 2, 2, Eigen::ColMajor>::Identity(2, 2);
  a.block(2, 0, 2, 2) =
      *(tjj + 2) * Eigen::Matrix<T, 2, 2, Eigen::ColMajor>::Identity(2, 2);
  a.block(2, 2, 2, 2) =
      eigentii +
      *(tjj + 3) * Eigen::Matrix<T, 2, 2, Eigen::ColMajor>::Identity(2, 2);

  x = a.inverse() * b;
  for (int64_t i = 0; i < 4; i++) {
    *(tij + i) = *(x.data() + i);
  }
};

template <typename T>
bool MatrixSquareRootCpuKernelMod::InnerRealComputeKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs) {
  auto dims = input_shape_.size();
  int64_t n = input_shape_[dims-1];
  auto aptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto xptr = reinterpret_cast<T *>(outputs[0]->addr);
  int64_t data_num = 1;
  data_num = GetNumElements(input_shape_.begin(), input_shape_.end(), data_num);
  const int64_t mat_size = n * n;
  const int64_t batch = data_num / mat_size;
  const int64_t kParallelDataNum = 16 * mat_size;
  if (data_num >= kParallelDataNum) {
    auto sharder_matrix_square_root = [&](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; i++) {
        auto single_compute_result =
            InnerRealSingleCompute<T>(aptr + i * mat_size, xptr + i * mat_size, n);
        if (single_compute_result != kMatrixSquareRootComputeOk) {
          return kMatrixSquareRootComputeFailed;
        }
      }
	    return kMatrixSquareRootComputeOk;
    };
    ParallelLaunchAutoSearch(sharder_matrix_square_root, batch, this, &parallel_search_info_);
  } else {
    for (int64_t i = 0; i < batch; i++) {
      auto single_compute_result =
          InnerRealSingleCompute<T>(aptr + i * mat_size, xptr + i * mat_size, n);
      if (single_compute_result != kMatrixSquareRootComputeOk) {
        return kMatrixSquareRootComputeFailed;
      }
    }
  }

  return kMatrixSquareRootComputeOk;
};

template <typename T>
bool MatrixSquareRootCpuKernelMod::InnerRealSingleCompute(T* aptr, T*xptr, int64_t n) {
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> a(n, n);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> r;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> tmatrix(n, n);

  for (int i = 0; i < n * n; i++) {
    *(a.data() + i) = *(aptr + i);
  }

  Eigen::RealSchur<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
      decomposer(a, true);
  r = decomposer.matrixT();
  std::vector<int> cplx;
  std::vector<int> position;

  for (int64_t i = 0; i < n; i++) {
    cplx.emplace_back(1);
    if (i < n - 1) {
      if (abs(r(i + 1, i)) > 1e-16) {
        *(cplx.rbegin()) = 2;
        i++;
      }
    }
  }
  Eigen::Index m = cplx.size();
  position.resize(m);
  position[0] = 0;
  for (int64_t i = 1; i < m; i++) {
    position[i] = position[i - 1] + cplx[i - 1];
  }

  std::vector<std::vector<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>>
      rmap(m);
  std::vector<std::vector<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>>
      tmap(m);
  for (int64_t i = 0; i < m; i++) {
    rmap[i].resize(m - i);
    tmap[i].resize(m - i);
  }

  for (int64_t i = 0; i < m; i++) {
    for (int64_t j = i; j < m; j++) {
      rmap[i][j - i] = r.block(position[i], position[j], cplx[i], cplx[j]);
    }
  }

  for (int64_t i = 0; i < m; i++) {
    if (cplx[i] == 1) {
      if (*(rmap[i][0].data()) <= 0) {
        MS_EXCEPTION(ValueError) << "For MatrixSquareRoot, Tensor input has no square root.";
        return kMatrixSquareRootComputeFailed;
      }
      tmap[i][0] =
          Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>(1,
                                                                            1);
      tmap[i][0](0) = sqrt(*(rmap[i][0].data()));
    } else {
      tmap[i][0] =
          Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>(2,
                                                                            2);
      R2SquareRoot(rmap[i][0].data(), tmap[i][0].data());
    }
  }

  for (size_t i = 1; i < cplx.size(); i++) {
    for (size_t j = 0; j < cplx.size() - i; j++) {
      int k1 = j;
      int k2 = j + i;
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> rhs =
          rmap[j][i];
      for (size_t k = 1; k < i; k++) {
        rhs = rhs - tmap[j][k] * tmap[j + k][i - k];
      }
      tmap[j][i] =
          Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>(
              cplx[k1], cplx[k2]);
      if (cplx[k1] * cplx[k2] == 1) {
        if (tmap[k1][0](0) + tmap[k2][0](0) != 0) {
          tmap[j][i](0) = rhs(0) / (tmap[k1][0](0) + tmap[k2][0](0));
        } else {
          MS_EXCEPTION(ValueError) << "For MatrixSquareRoot, Cannot div by 0.";
          return kMatrixSquareRootComputeFailed;
        }
      } else if (cplx[k1] == 1 && cplx[k2] == 2) {
        LinearSolve21(tmap[k2][0].data(), tmap[k1][0].data(), tmap[j][i].data(),
                      rhs.data(), true);
      } else if (cplx[k1] == 2 && cplx[k2] == 1) {
        LinearSolve21(tmap[k1][0].data(), tmap[k2][0].data(), tmap[j][i].data(),
                      rhs.data(), false);
      } else {
        LinearSolve22(tmap[k1][0].data(), tmap[k2][0].data(), tmap[j][i].data(),
                      rhs.data());
      }
    }
  }

  tmatrix.setZero();
  for (int64_t i = 0; i < m; i++) {
    for (int64_t j = i; j < m; j++) {
      tmatrix.block(position[i], position[j], cplx[i], cplx[j]) =
          tmap[i][j - i];
    }
  }

  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> u =
      decomposer.matrixU();
  tmatrix = u * tmatrix * u.transpose();
  for (int64_t i = 0; i < n * n; i++) {
    *(xptr + i) = *(tmatrix.data() + i);
  }

  return kMatrixSquareRootComputeOk;
}

template <typename T>
bool MatrixSquareRootCpuKernelMod::InnerComplexComputeKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs) {
  auto dims = input_shape_.size();
  int64_t n = input_shape_[dims-1];
  auto aptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto xptr = reinterpret_cast<T *>(outputs[0]->addr);
  int64_t data_num = 1;
  data_num = GetNumElements(input_shape_.begin(), input_shape_.end(), data_num);
  const int64_t mat_size = n * n;
  const int64_t batch = data_num / mat_size;
  const int64_t kParallelDataNum = 16 * mat_size;
  if (data_num >= kParallelDataNum) {
    auto sharder_matrix_square_root = [&](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; i++) {
        auto single_compute_result =
            InnerComplexSingleCompute<T>(aptr + i * mat_size, xptr + i * mat_size, n);
        if (single_compute_result != kMatrixSquareRootComputeOk) {
          return kMatrixSquareRootComputeFailed;
        }
      }
	  return kMatrixSquareRootComputeOk;
    };
    ParallelLaunchAutoSearch(sharder_matrix_square_root, batch, this, &parallel_search_info_);
  } else {
    for (int64_t i = 0; i < batch; i++) {
      auto single_compute_result =
          InnerComplexSingleCompute<T>(aptr + i * mat_size, xptr + i * mat_size, n);
      if (single_compute_result != kMatrixSquareRootComputeOk) {
        return kMatrixSquareRootComputeFailed;
      }
    }
  }

  return kMatrixSquareRootComputeOk;
};

template<typename T>
bool MatrixSquareRootCpuKernelMod::InnerComplexSingleCompute(T* aptr, T*xptr, int64_t n) {
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> a(n, n);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> r;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> tmatrix(n, n);

  for (int i = 0; i < n * n; i++) {
    *(a.data() + i) = *(aptr + i);
  }

  Eigen::ComplexSchur<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
      decomposer(a, true);
  r = decomposer.matrixT();

  std::vector<int> cplx;
  std::vector<int> position;

  for (int64_t i = 0; i < n; i++) {
    cplx.emplace_back(1);
    if (i < n - 1) {
      if (false) {
        *(cplx.rbegin()) = 2;
        i++;
      }
    }
  }

  Eigen::Index m = cplx.size();
  position.resize(m);
  position[0] = 0;
  for (int64_t i = 1; i < m; i++) {
    position[i] = position[i - 1] + cplx[i - 1];
  }

  std::vector<std::vector<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>>
      rmap(m);
  std::vector<std::vector<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>>
      tmap(m);
  for (int64_t i = 0; i < m; i++) {
    rmap[i].resize(m - i);
    tmap[i].resize(m - i);
  }

  for (int64_t i = 0; i < m; i++) {
    for (int64_t j = i; j < m; j++) {
      rmap[i][j - i] = r.block(position[i], position[j], cplx[i], cplx[j]);
    }
  }

  for (int64_t i = 0; i < m; i++) {
    if (cplx[i] == 1) {
      tmap[i][0] =
          Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>(1,
                                                                            1);
      tmap[i][0](0) = sqrt(*(rmap[i][0].data()));
    }
  }

  for (size_t i = 1; i < cplx.size(); i++) {
    for (size_t j = 0; j < cplx.size() - i; j++) {
      int k1 = j;
      int k2 = j + i;
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> rhs =
          rmap[j][i];
      for (size_t k = 1; k < i; k++) {
        rhs = rhs - tmap[j][k] * tmap[j + k][i - k];
      }
      tmap[j][i] =
          Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>(
              cplx[k1], cplx[k2]);
      if (cplx[k1] * cplx[k2] == 1) {
        if (abs(tmap[k1][0](0) + tmap[k2][0](0)) != 0) {
          tmap[j][i](0) = rhs(0) / (tmap[k1][0](0) + tmap[k2][0](0));
        } else {
          MS_EXCEPTION(ValueError) << "For MatrixSquareRoot, Cannot div by 0.";
          return kMatrixSquareRootComputeFailed;
        }
      }
    }
  }

  tmatrix.setZero();
  for (int64_t i = 0; i < m; i++) {
    for (int64_t j = i; j < m; j++) {
      tmatrix.block(position[i], position[j], cplx[i], cplx[j]) =
          tmap[i][j - i];
    }
  }

  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> u =
      decomposer.matrixU();
  tmatrix = u * tmatrix * u.transpose();
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> sqrt_matrix = a.sqrt();
  for (int64_t i = 0; i < n * n; i++) {
    *(xptr + i) = *(sqrt_matrix.data() + i);
  }

  return kMatrixSquareRootComputeOk;
}

void MatrixSquareRootCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "MatrixSquareRoot does not support this kernel data type: " << kernel_attr;
  }
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if(AnfAlgo::IsShapesDynamic({input_shape_})) {
    return;
  }
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  input_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  output_dtype_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  kernel_func_ = func_list_[index].second;
}

template <typename T>
bool MatrixSquareRootCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                     const std::vector<AddressPtr> &,
                                                     const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);

  auto dims = input_shape_.size();
  int64_t total_size = 1;
  total_size = GetNumElements(input_shape_.begin(), input_shape_.end(), total_size);
  if(total_size == 0) {
    MS_EXCEPTION(ValueError) << "For " << kernel_name_ << "Input0 is empty tensor.";
    return kMatrixSquareRootComputeFailed;
  }
  if(input_shape_.size() < 2) {
    MS_EXCEPTION(ValueError) << "For " << kernel_name_ << "Tensor input0 is not square.";
    return kMatrixSquareRootComputeFailed;
  }
  if(input_shape_[dims-1] != input_shape_[dims-2]) {
    MS_EXCEPTION(ValueError) << "For " << kernel_name_ << "Tensor input0 is not square.";
    return kMatrixSquareRootComputeFailed;
  }
  if(output_shape_.size() < 2) {
    MS_EXCEPTION(ValueError) << "For " << kernel_name_ << "Tensor output0 is not square.";
    return kMatrixSquareRootComputeFailed;
  }
  if((input_shape_[dims-1] != output_shape_[dims-1]) || (input_shape_[dims-2] != output_shape_[dims-2])) {
    MS_EXCEPTION(ValueError) << "For " << kernel_name_ << "Tensor input&y's shape mismatch.";
    return kMatrixSquareRootComputeFailed;
  }
  if(input_dtype_ != output_dtype_) {
    MS_EXCEPTION(TypeError) << "For " << kernel_name_ << "Tensor data type mismatch.";
    return kMatrixSquareRootComputeFailed;
  }

  bool compute_status = kMatrixSquareRootComputeOk;
  switch (input_dtype_) {
    case kNumberTypeFloat32:
        compute_status = InnerRealComputeKernel<T>(inputs, outputs);
        break;
    case kNumberTypeFloat64:
        compute_status = InnerRealComputeKernel<T>(inputs, outputs);
        break;
    case kNumberTypeComplex64:
        compute_status = InnerComplexComputeKernel<std::complex<T>>(inputs, outputs);
        break;
    case kNumberTypeComplex128:
        compute_status = InnerComplexComputeKernel<std::complex<T>>(inputs, outputs);
        break;
    default:
      MS_EXCEPTION(TypeError) << "For " << kernel_name_ << ", unsupported input data type: " 
        << TypeIdLabel(input_dtype_) << ".";
      compute_status = kMatrixSquareRootComputeFailed;
  }
  return compute_status;
}

std::vector<std::pair<KernelAttr, MatrixSquareRootCpuKernelMod::MatrixSquareRootFunc>>
  MatrixSquareRootCpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &MatrixSquareRootCpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &MatrixSquareRootCpuKernelMod::LaunchKernel<double>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
     &MatrixSquareRootCpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
     &MatrixSquareRootCpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> MatrixSquareRootCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, MatrixSquareRootFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, MatrixSquareRoot, MatrixSquareRootCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
