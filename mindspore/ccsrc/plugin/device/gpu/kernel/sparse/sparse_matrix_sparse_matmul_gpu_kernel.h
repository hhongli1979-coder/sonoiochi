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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPARSE_MATRIX_SPARSE_MATMUL_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPARSE_MATRIX_SPARSE_MATMUL_GPU_KERNEL_H_
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <algorithm>
#include <functional>
#include <map>
#include "abstract/utils.h"
#include "plugin/factory/ms_factory.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "mindspore/core/ops/sparse_matrix_sparse_mat_mul.h"
namespace mindspore {
namespace kernel {
class SparseMatrixSparseMatMulGpuKernelMod : public NativeGpuKernelMod {
 public:
  SparseMatrixSparseMatMulGpuKernelMod() {
    handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCuSparseHandle();
    cusparseSetPointerMode(handle_, CUSPARSE_POINTER_MODE_HOST);
    ResetResource();
  }
  ~SparseMatrixSparseMatMulGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *cuda_stream) override {
    stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

 protected:
  void ResetResource() noexcept {
    x1_num_rows = 0;
    x1_num_cols = 0;
    x1_nnz = 0;
    x2_num_rows = 0;
    x2_num_cols = 0;
    x2_nnz = 0;
    C_num_rows1 = 0;
    C_num_cols1 = 0;
    C_nnz1 = 0;
    transpose_a = false;
    transpose_b = false;
    input_size_list_.clear();
    output_size_list_.clear();
  }

  std::vector<KernelAttr> GetOpSupport() override;
  void SyncData() override;
  std::vector<KernelTensorPtr> GetOutputs() override { return outputs_; }

 private:
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);
  template <typename T>
  void MatrixTranspose(int m, int n, int nnz, void *csrVal, const int *csrRowPtr, const int *csrColInd, void *csrVal_t,
                       int *csrRowPtr_t, int *csrColInd_t);

  template <typename T>
  void Compute(int *h_y_batch_num, const std::vector<int> &h_x1_batch_num, const std::vector<int> &h_x2_batch_num,
               int *x1_row_pointers, int *x1_col_indices, T *x1_values, int *x2_row_pointers, int *x2_col_indices,
               T *x2_values, int *y_row_pointers, int *y_col_indices, T *y_values, int batch);

  using SparseMatrixSparseMatMulFunc =
    std::function<bool(SparseMatrixSparseMatMulGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;

 private:
  cusparseHandle_t handle_{nullptr};
  cusparseSpMatDescr_t x1_descr_;
  cusparseSpMatDescr_t x2_descr_;
  cusparseSpMatDescr_t y_descr_;
  cusparseSpGEMMDescr_t spgemmDesc;

  std::vector<KernelTensorPtr> outputs_{};
  SparseMatrixSparseMatMulFunc kernel_func_{};

  cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
  cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
  cusparseIndexBase_t idxBase = CUSPARSE_INDEX_BASE_ZERO;

  cudaDataType computeType = CUDA_R_32F;
  cusparseAction_t action = CUSPARSE_ACTION_NUMERIC;
  cusparseCsr2CscAlg_t alg = CUSPARSE_CSR2CSC_ALG1;
  float alpha = 1.0;
  float beta = 0.0;
  int batched_rank = 3;
  int x1_num_rows;
  int x1_num_cols;
  int x1_nnz;
  int x2_num_rows;
  int x2_num_cols;
  int x2_nnz;
  int64_t C_num_rows1 = 0;
  int64_t C_num_cols1 = 0;
  int64_t C_nnz1 = 0;
  bool transpose_a;
  bool transpose_b;

  cudaStream_t stream;
  int rank = 0;
  static std::vector<std::pair<KernelAttr, SparseMatrixSparseMatMulFunc>> func_list_;
  std::vector<std::vector<size_t>> ele_size_vec;
  enum InputList {
    X1_DENSE_SHAPE,
    X1_BATCH_POINTERS,
    X1_ROW_POINTERS,
    X1_COL_INDICES,
    X1_VALUES,
    X2_DENSE_SHAPE,
    X2_BATCH_POINTERS,
    X2_ROW_POINTERS,
    X2_COL_INDICES,
    X2_VALUES
  };
  int batch_ele = 1;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPARSE_MATRIX_SPARSE_MATMUL_GPU_KERNEL_H_
