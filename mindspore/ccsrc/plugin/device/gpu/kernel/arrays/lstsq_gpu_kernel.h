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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_ARRAYS_LSTSQ_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_ARRAYS_LSTSQ_GPU_KERNEL_H_
#include <vector>
#include <memory>
#include <utility>
#include <map>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"

namespace mindspore {
namespace kernel {
class LstsqGpuKernelMod : public NativeGpuKernelMod {
 public:
  LstsqGpuKernelMod() = default;
  ~LstsqGpuKernelMod() override = default;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;
//  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
//              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
//    if (is_null_input_) {
//      return true;
//    }
//    cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
//    return kernel_func_(this, inputs, workspace, outputs);
//  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override;
//  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }
 private:
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                    const std::vector<AddressPtr> &outputs);
//  bool LstsqfuncD(double *mat_A, double *mat_B, double *mat_X, double *mat_AAT, double * mat_A_inv,
//                                     double *mat_AA_inv, double *a_batch_addr[], double *inv_batch_addr[], int *pivo_addr,
//                                   int *info_addr, std::vector<double *>a_addr, std::vector<double *>inv_addr);
//  bool LstsqfuncS(float *mat_A, float *mat_B, float *mat_X, float *mat_AAT, float * mat_A_inv,
//                                   float *mat_AA_inv, float **a_batch_addr, float **inv_batch_addr, int *pivo_addr,
//                                   int *info_addr, std::vector<float *>a_addr, std::vector<float *>inv_addr);

  using KernelFunc =
    std::function<bool(LstsqGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
  KernelFunc kernel_func_{};
  static std::vector<std::pair<KernelAttr, KernelFunc>> func_list_;
  int m_{0};
  int k_{0};
  int n_{0};
  bool flag_{true};
  int type_size_{0};
  bool is_null_input_{false};
  size_t l_work_{0};
  size_t a_size_{0};
  size_t b_size_{0};
  size_t x_size_{0};
  size_t a_inv_size_{0};
  cusolverDnHandle_t handle_{nullptr};
  cublasHandle_t handle_blas_{nullptr};
  cudaStream_t cuda_stream_{nullptr};
  cublasGemmAlgo_t algo_;
  cudaDataType_t dtype_a_;
  cudaDataType_t dtype_b_;
  cudaDataType_t dtype_x_;
//  cusolverStatus_t cu_status_{CUSOLVER_STATUS_SUCCESS};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_ARRAYS_LSTSQ_SOLVE_GPU_KERNEL_H_
