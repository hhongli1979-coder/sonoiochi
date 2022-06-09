/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_MATRIXPOWER_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_MATRIXPOWER_HELPER_H_
#include <memory>
#include <string>
#include <vector>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"

namespace mindspore {
namespace cukernel {
class MatrixPowerAttr : public GpuKernelAttrBase {
 public:
  MatrixPowerAttr() = default;
  ~MatrixPowerAttr() override = default;
  int64_t power_value;
  TypeId dtype;
};

template <typename T, typename S>
class MatrixPowerHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit MatrixPowerHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    is_null_input_ = false;
  }

  virtual ~MatrixPowerHelperGpuKernel() = default;

  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    constexpr size_t INPUT_NUM = 1;
    constexpr size_t OUTPUT_NUM = 1;
    ResetResource();
    int inp_flag = CalShapesSizeInBytes<T>(input_shapes, INPUT_NUM, kernel_name_, "input_shapes", &input_size_list_);
    if (inp_flag == -1) {
      return inp_flag;
    }

    input_shape_ = input_shapes[0];
    int out_flag =
      CalShapesSizeInBytes<T>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes", &output_size_list_);
    if (out_flag == -1) {
      return out_flag;
    }

    input_size_ = output_size_list_[0];

    int64_t dims = static_cast<int64_t>(input_shape_.size());
    m_ = input_shape_[dims - SizeToInt(kIndex2)];
    batch_ = 1;
    for (int64_t i = 0; i < dims - SizeToInt(kIndex2); i++) {
      batch_ *= static_cast<int64_t>(input_shape_[i]);
    }
    work_size_list_.clear();
    work_size_list_.emplace_back(input_size_);
    work_size_list_.emplace_back(batch_ * sizeof(T *));
    work_size_list_.emplace_back(batch_ * sizeof(T *));
    work_size_list_.emplace_back(batch_ * m_ * sizeof(int));
    work_size_list_.emplace_back(batch_ * sizeof(int));

    is_null_input_ = (inp_flag == 1 || out_flag == 1);
    return CheckKernelParam();
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }
    power_value_ = attr_ptr_->power_value;
    T *input_ptr = nullptr;
    T *output_ptr = nullptr;

    int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_ptr);
    if (flag != 0) {
      return flag;
    }

    flag = GetDeviceAddress<T>(output_ptrs, 0, kernel_name_, &output_ptr);
    if (flag != 0) {
      return flag;
    }

    if (power_value_ == 0) {
      ComputeMatrixPower0(output_ptr, m_, cuda_stream);
      return 0;
    }

    if (power_value_ == 1) {
      cudaMemcpyAsync(output_ptr, input_ptr, input_size_, cudaMemcpyDeviceToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream));
      return 0;
    }

    T *compute_input_addr = nullptr;
    T **lu_batch_addr = nullptr;
    T **inv_batch_addr = nullptr;
    int *pivo_addr = nullptr;
    int *info_addr = nullptr;

    flag = GetDeviceAddress<T>(work_ptrs, 0, kernel_name_, &compute_input_addr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<T *>(work_ptrs, 1, kernel_name_, &lu_batch_addr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<T *>(work_ptrs, kIndex2, kernel_name_, &inv_batch_addr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<int>(work_ptrs, kIndex3, kernel_name_, &pivo_addr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<int>(work_ptrs, kIndex4, kernel_name_, &info_addr);
    if (flag != 0) {
      return flag;
    }

    lu_addr_.resize(batch_);
    inv_addr_.resize(batch_);
    for (int64_t i = 0; i < batch_; i++) {
      lu_addr_[i] = compute_input_addr + i * m_ * m_;
      inv_addr_[i] = output_ptr + i * m_ * m_;
    }

    handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCublasHandle();
    CHECK_CUBLAS_RET_WITH_ERROR(cublasSetStream(handle_, reinterpret_cast<cudaStream_t>(cuda_stream)),
                                "cublasSetStream failed");

    if (power_value_ > 0) {
      ComputeMatrixPower(input_ptr, output_ptr, handle_, power_value_);
      return 0;
    }

    if (power_value_ < 0) {
      cudaMemcpyAsync(compute_input_addr, input_ptr, input_size_, cudaMemcpyDeviceToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream));
      cudaMemcpyAsync(lu_batch_addr, lu_addr_.data(), sizeof(T *) * batch_, cudaMemcpyHostToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream));
      cudaMemcpyAsync(inv_batch_addr, inv_addr_.data(), sizeof(T *) * batch_, cudaMemcpyHostToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream));
      cublasSgetrfBatched(handle_, m_, reinterpret_cast<float **>(lu_batch_addr), m_, pivo_addr, info_addr, batch_);
      cublasSgetriBatched(handle_, m_, reinterpret_cast<float **>(lu_batch_addr), m_, pivo_addr,
                          reinterpret_cast<float **>(inv_batch_addr), m_, info_addr, batch_);
      if (power_value_ == -1) {
        return 0;
      }

      cudaMemcpyAsync(input_ptr, output_ptr, input_size_, cudaMemcpyDeviceToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream));
      power_value_ = -power_value_;

      ComputeMatrixPower(input_ptr, output_ptr, handle_, power_value_);
      return 0;
    }

    return 0;
  }

  void ComputeMatrixPower(T *input_ptr, T *output_ptr, cublasHandle_t handle_, int64_t power_value_) {
    T *input1_ptr = nullptr;
    input1_ptr = input_ptr;
    dtype_a_ = (dtype_ == kNumberTypeFloat32) ? CUDA_R_32F : CUDA_R_16F;
    if (dtype_ == kNumberTypeFloat64) dtype_a_ = CUDA_R_64F;
    T alpha = static_cast<T>(1.0f);
    T beta = static_cast<T>(0.0f);
    cudaDataType_t compute_type = (dtype_a_ == CUDA_R_32F) ? CUDA_R_32F : CUDA_R_16F;
    if (dtype_a_ == CUDA_R_64F) compute_type = CUDA_R_64F;
    const int lda = SizeToInt(m_);
    const int ldb = SizeToInt(m_);
    const int ldc = SizeToInt(m_);
    auto stride_a = SizeToInt(m_ * m_);
    auto stride_b = SizeToInt(m_ * m_);
    auto stride_c = SizeToInt(m_ * m_);
    transpose_x1_ = CUBLAS_OP_N;
    transpose_x2_ = CUBLAS_OP_N;
    algo_ = CUBLAS_GEMM_DEFAULT;

    for (int i = 0; i < power_value_ - 1; i++) {
       CHECK_CUBLAS_RET_WITH_ERROR(cublasGemmStridedBatchedEx(handle_, transpose_x2_, transpose_x1_, SizeToInt(m_), SizeToInt(m_), SizeToInt(m_),
                                   &alpha, input1_ptr, dtype_a_, ldb, stride_b, input_ptr, dtype_a_, lda, stride_a,
                                   &beta, output_ptr, dtype_a_, ldc, stride_c, batch_, compute_type, algo_), 
                                   "cublasGemmStridedBatchedEx Fail");
      input1_ptr = output_ptr;
    }
  }

  void ComputeMatrixPower0(T *output_ptr, int64_t m_, void *cuda_stream) {
    identity_matrices_.resize(batch_);
    identity_matrix_.resize(m_ * m_);
    for (int64_t i = 0; i < m_; i++) {
      for (int64_t j = 0; j < m_; j++) {
        if (i == j) {
          identity_matrix_[i * m_ + j] = 1.0;
        } else {
          identity_matrix_[i * m_ + j] = 0.0;
        }
      }
    }
    for (int64_t i = 0; i < batch_; i++) {
      identity_matrices_[i] = output_ptr + i * m_ * m_;
      cudaMemcpyAsync(output_ptr + i * m_ * m_, identity_matrix_.data(), sizeof(T) * m_ * m_, cudaMemcpyHostToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream));
    }
  }

  void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
    attr_ptr_ = std::dynamic_pointer_cast<MatrixPowerAttr>(kernel_attr);
  }

 protected:
  int CheckKernelParam() override {
    power_value_ = attr_ptr_->power_value;
    dtype_ = attr_ptr_->dtype;
    if (dtype_ == kNumberTypeFloat16 && power_value_ < 0) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', n < 0 is not implemented for 'Half'.";
      return -1;
    }
    return 0;
  }

 private:
  int64_t power_value_;
  std::shared_ptr<MatrixPowerAttr> attr_ptr_;
  std::vector<int64_t> input_shape_;
  int64_t input_size_;
  std::vector<T> identity_matrix_;
  std::vector<T *> identity_matrices_;
  bool is_null_input_;
  int64_t batch_;
  int64_t m_;
  cublasOperation_t transpose_x1_;
  cublasOperation_t transpose_x2_;
  cublasHandle_t handle_;
  cudaDataType_t dtype_a_;
  cublasGemmAlgo_t algo_;
  std::vector<T *> lu_addr_;
  std::vector<T *> inv_addr_;
  TypeId dtype_;
};
}  // namespace cukernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_MATRIXPOWER_HELPER_H_
