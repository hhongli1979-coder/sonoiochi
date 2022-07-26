/**
 * Copyright 2022Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/sparse/sparse_matrix_sparse_matmul_gpu_kernel.h"

namespace mindspore {
namespace kernel {
template <typename T>
void SparseMatrixSparseMatMulGpuKernelMod::MatrixTranspose(int m, int n, int nnz, void *csrVal, const int *csrRowPtr,
                                                           const int *csrColInd, void *csrVal_t, int *csrRowPtr_t,
                                                           int *csrColInd_t) {
  size_t csc_buffer_size;
  void *csc_buffer = nullptr;

  CHECK_CUSPARSE_RET_WITH_EXCEPT(
    cusparseCsr2cscEx2_bufferSize(handle_, m, n, nnz, csrVal, csrRowPtr, csrColInd, csrVal_t, csrRowPtr_t, csrColInd_t,
                                  computeType, action, idxBase, alg, &csc_buffer_size),
    "cusparseCsr2cscEx2_bufferSize failed.");
  cudaMalloc(reinterpret_cast<void **> & csc_buffer, csc_buffer_size);
  CHECK_CUSPARSE_RET_WITH_EXCEPT(
    cusparseCsr2cscEx2(handle_, m, n, nnz, csrVal, csrRowPtr, csrColInd, csrVal_t, csrRowPtr_t, csrColInd_t,
                       computeType, action, idxBase, alg, csc_buffer),
    "cusparseCsr2cscEx2 failed.");
}

bool SparseMatrixSparseMatMulGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                const std::vector<KernelTensorPtr> &inputs,
                                                const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->GetPrim()->name();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::SparseMatrixSparseMatMul>(base_operator);
  transpose_a = kernel_ptr->get_transpose_a();
  transpose_b = kernel_ptr->get_transpose_b();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the kernel type should be in [unit8, uint16, uint32, uint64, int8, "
                  << "int16, int32, int64, float16, float32, float64, bool], but got: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;

  for (size_t i = 0; i < inputs.size(); i++) {
    std::vector<int64_t> input_shape = std::vector<int64_t>(inputs.at(i)->GetDeviceShapeAdaptively().begin(),
                                                            inputs.at(i)->GetDeviceShapeAdaptively().end());

    size_t input_elements_ = std::accumulate(input_shape.begin(), input_shape.end(), 1, std::multiplies<int64_t>());
    size_t unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(i).first);
    std::vector<size_t> temp{input_elements_, unit_size_};
    ele_size_vec.push_back(temp);
    input_size_list_.push_back(input_elements_ * unit_size_);
  }

  rank = ele_size_vec[InputList::X1_DENSE_SHAPE][0];
  x1_nnz = ele_size_vec[InputList::X1_VALUES][0];
  x2_nnz = ele_size_vec[InputList::X2_VALUES][0];
  batch_ele = ele_size_vec[InputList::X1_BATCH_POINTERS][0];
  for (size_t i = 0; i < outputs.size(); i++) {
    std::vector<int64_t> output_shape = std::vector<int64_t>(outputs.at(i)->GetDeviceShapeAdaptively().begin(),
                                                             outputs.at(i)->GetDeviceShapeAdaptively().end());
    size_t output_elements_ = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());
    size_t unit_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(i).first);
    output_size_list_.push_back(output_elements_ * unit_size_);
  }
  return true;
}

int SparseMatrixSparseMatMulGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                 const std::vector<KernelTensorPtr> &inputs,
                                                 const std::vector<KernelTensorPtr> &outputs,
                                                 const std::map<uint32_t, tensor::TensorPtr> &) {
  outputs_ = outputs;
  return 0;
}

template <typename T>
void SparseMatrixSparseMatMulGpuKernelMod::Compute(int *h_y_batch_num, const std::vector<int> &h_x1_batch_num,
                                                   const std::vector<int> &h_x2_batch_num, int *x1_row_pointers,
                                                   int *x1_col_indices, T *x1_values, int *x2_row_pointers,
                                                   int *x2_col_indices, T *x2_values, int *y_row_pointers,
                                                   int *y_col_indices, T *y_values, int batch) {
  for (int batch_index = 0; batch_index < batch; batch_index++) {
    int m = x1_num_rows;
    int n = x1_num_cols;
    int k = x2_num_cols;
    void *x1_Val_t = nullptr;
    int *x1_RowPtr_t = nullptr;
    int *x1_ColInd_t = nullptr;

    void *x2_Val_t = nullptr;
    int *x2_RowPtr_t = nullptr;
    int *x2_ColInd_t = nullptr;

    int current_x1_nnz = h_x1_batch_num[batch_index + 1] - h_x1_batch_num[batch_index];
    int current_x2_nnz = h_x2_batch_num[batch_index + 1] - h_x2_batch_num[batch_index];

    auto x1_compute_row = x1_row_pointers + batch_index * (x1_num_rows + 1);
    auto x1_compute_col = x1_col_indices + h_x1_batch_num[batch_index];
    auto x1_compute_val = x1_values + h_x1_batch_num[batch_index];

    auto x2_compute_row = x2_row_pointers + batch_index * (x2_num_rows + 1);
    auto x2_compute_col = x2_col_indices + h_x2_batch_num[batch_index];
    auto x2_compute_val = x2_values + h_x2_batch_num[batch_index];

    if (transpose_a) {
      cudaMalloc(reinterpret_cast<void **> & x1_Val_t, current_x1_nnz * sizeof(T));
      cudaMalloc(reinterpret_cast<void **> & x1_RowPtr_t, (n + 1) * sizeof(int));
      cudaMalloc(reinterpret_cast<void **> & x1_ColInd_t, current_x1_nnz * sizeof(int));

      MatrixTranspose<T>(m, n, current_x1_nnz, x1_compute_val, x1_compute_row, x1_compute_col, x1_Val_t, x1_RowPtr_t,
                         x1_ColInd_t);

      x1_compute_row = x1_RowPtr_t;
      x1_compute_col = x1_ColInd_t;
      x1_compute_val = reinterpret_cast<T *> x1_Val_t;
      m = x1_num_cols;
      n = x1_num_rows;
    }

    if (transpose_b) {
      cudaMalloc(reinterpret_cast<void **> & x2_Val_t, current_x2_nnz * sizeof(T));
      cudaMalloc(reinterpret_cast<void **> & x2_RowPtr_t, (k + 1) * sizeof(int));
      cudaMalloc(reinterpret_cast<void **> & x2_ColInd_t, current_x2_nnz * sizeof(int));
      MatrixTranspose<T>(n, k, current_x2_nnz, x2_compute_val, x2_compute_row, x2_compute_col, x2_Val_t, x2_RowPtr_t,
                         x2_ColInd_t);

      x2_compute_row = x2_RowPtr_t;
      x2_compute_col = x2_ColInd_t;
      x2_compute_val = reinterpret_cast<T *> x2_Val_t;
      n = x2_num_cols;
      k = x2_num_rows;
    }
    void *dBuffer1 = NULL, *dBuffer2 = NULL;
    size_t bufferSize1 = 0, bufferSize2 = 0;
    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseCreateCsr(&x1_descr_, m, n, current_x1_nnz, x1_compute_row, x1_compute_col, x1_compute_val,
                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
      "X1 Create descriptor failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseCreateCsr(&x2_descr_, n, k, current_x2_nnz, x2_compute_row, x2_compute_col, x2_compute_val,
                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
      "X2 Create descriptor failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(cusparseCreateCsr(&y_descr_, m, k, 0, NULL, NULL, NULL, CUSPARSE_INDEX_32I,
                                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
                                   "Y Create descriptor failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(cusparseSpGEMM_createDescr(&spgemmDesc), "SpGEMM Create descriptor failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseSpGEMM_workEstimation(handle_, opA, opB, &alpha, x1_descr_, x2_descr_, &beta, y_descr_, computeType,
                                    CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, NULL),
      "cusparseSpGEMM_workEstimation step1 failed.");

    cudaMalloc(reinterpret_cast<void **> & dBuffer1, bufferSize1);

    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseSpGEMM_workEstimation(handle_, opA, opB, &alpha, x1_descr_, x2_descr_, &beta, y_descr_, computeType,
                                    CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, dBuffer1),
      "cusparseSpGEMM_workEstimation step2 failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseSpGEMM_compute(handle_, opA, opB, &alpha, x1_descr_, x2_descr_, &beta, y_descr_, computeType,
                             CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, NULL),
      "cusparseSpGEMM_compute failed.");

    cudaMalloc(reinterpret_cast<void **> & dBuffer2, bufferSize2);

    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseSpGEMM_compute(handle_, opA, opB, &alpha, x1_descr_, x2_descr_, &beta, y_descr_, computeType,
                             CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, dBuffer2),
      "cusparseSpGEMM_compute failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(cusparseSpMatGetSize(y_descr_, &C_num_rows1, &C_num_cols1, &C_nnz1),
                                   "cusparseSpMatGetSize failed.");
    CHECK_CUSPARSE_RET_WITH_EXCEPT(
      cusparseCsrSetPointers(y_descr_, y_row_pointers + (C_num_rows1 + 1) * batch_index,
                             y_col_indices + h_y_batch_num[batch_index], y_values + h_y_batch_num[batch_index]),
      "cusparseCsrSetPointers failed.");

    CHECK_CUSPARSE_RET_WITH_EXCEPT(cusparseSpGEMM_copy(handle_, opA, opB, &alpha, x1_descr_, x2_descr_, &beta, y_descr_,
                                                       computeType, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc),
                                   "cusparseSpGEMM_copy failed.");
    int current_num = h_y_batch_num[batch_index] + C_nnz1;
    h_y_batch_num[batch_index + 1] = current_num;
  }
}

template <typename T>
bool SparseMatrixSparseMatMulGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                        const std::vector<AddressPtr> &workspace,
                                                        const std::vector<AddressPtr> &outputs) {
  int *x1_dense_shape = GetDeviceAddress<int>(inputs, 0);
  int *x1_batch_pointers = GetDeviceAddress<int>(inputs, 1);
  int *x1_row_pointers = GetDeviceAddress<int>(inputs, 2);
  int *x1_col_indices = GetDeviceAddress<int>(inputs, 3);
  T *x1_values = GetDeviceAddress<T>(inputs, 4);

  int *x2_dense_shape = GetDeviceAddress<int>(inputs, 5);
  int *x2_batch_pointers = GetDeviceAddress<int>(inputs, 6);
  int *x2_row_pointers = GetDeviceAddress<int>(inputs, 7);
  int *x2_col_indices = GetDeviceAddress<int>(inputs, 8);
  T *x2_values = GetDeviceAddress<T>(inputs, 9);

  int *y_dense_shape = GetDeviceAddress<int>(outputs, 0);
  int *y_batch_pointers = GetDeviceAddress<int>(outputs, 1);
  int *y_row_pointers = GetDeviceAddress<int>(outputs, 2);
  int *y_col_indices = GetDeviceAddress<int>(outputs, 3);
  T *y_values = GetDeviceAddress<T>(outputs, 4);

  std::vector<int> h_x1_dense_shape(rank);
  std::vector<int> h_x2_dense_shape(rank);
  std::vector<int> h_x1_batch_num(batch_ele);
  std::vector<int> h_x2_batch_num(batch_ele);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(h_x1_dense_shape.data(), x1_dense_shape, sizeof(int) * rank, cudaMemcpyDeviceToHost, stream),
    "cudaMemcpy failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(h_x2_dense_shape.data(), x2_dense_shape, sizeof(int) * rank, cudaMemcpyDeviceToHost, stream),
    "cudaMemcpy failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(h_x1_batch_num.data(), x1_batch_pointers, sizeof(int) * batch_ele, cudaMemcpyDeviceToHost, stream),
    "cudaMemcpy failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(h_x2_batch_num.data(), x2_batch_pointers, sizeof(int) * batch_ele, cudaMemcpyDeviceToHost, stream),
    "cudaMemcpy failed.");
  int idx = 0;
  int batch = 1;
  if (rank == batched_rank) {
    idx = 1;
    batch = h_x1_dense_shape[0];
  }

  x1_num_rows = h_x1_dense_shape[idx];
  x1_num_cols = h_x1_dense_shape[idx + 1];
  x2_num_rows = h_x2_dense_shape[idx];
  x2_num_cols = h_x2_dense_shape[idx + 1];
  std::vector<int> h_y_batch_num(batch + 1);
  h_y_batch_num[0] = 0;

  Compute<T>(h_y_batch_num.data(), h_x1_batch_num, h_x2_batch_num, x1_row_pointers, x1_col_indices, x1_values,
             x2_row_pointers, x2_col_indices, x2_values, y_row_pointers, y_col_indices, y_values, batch);

  C_nnz1 = h_y_batch_num[h_y_batch_num.size() - 1];
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(y_batch_pointers, h_y_batch_num.data(), sizeof(int) * h_y_batch_num.size(), cudaMemcpyHostToDevice,
                    stream),
    "cudaMemcpy failed.");
  std::vector<int> res_dense_shape;
  if (rank == batched_rank) {
    res_dense_shape = {batch, static_cast<int> C_num_rows1, static_cast<int> C_num_cols1};
    C_num_rows1 = (C_num_rows1 + 1) * batch;
  } else {
    res_dense_shape = {static_cast<int> C_num_rows1, static_cast<int> C_num_cols1};
    C_num_rows1 = C_num_rows1 + 1;
  }
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(y_dense_shape, res_dense_shape.data(), sizeof(int) * res_dense_shape.size(), cudaMemcpyHostToDevice,
                    stream),
    "cudaMemcpy failed.");
  return true;
}

void SparseMatrixSparseMatMulGpuKernelMod::SyncData() {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(stream),
                                     "SparseMatrixSparseMatMul cudaStreamSynchronized failed");
  std::vector<int64_t> output2_shape = {
    SizeToLong(C_num_rows1),
  };
  std::vector<int64_t> output3_shape = {
    SizeToLong(C_nnz1),
  };
  std::vector<int64_t> output4_shape = {
    SizeToLong(C_nnz1),
  };
  outputs_[kIndex2]->SetShapeVector(output2_shape);
  outputs_[kIndex3]->SetShapeVector(output3_shape);
  outputs_[kIndex4]->SetShapeVector(output4_shape);
}

std::vector<std::pair<KernelAttr, SparseMatrixSparseMatMulGpuKernelMod::SparseMatrixSparseMatMulFunc>>
  SparseMatrixSparseMatMulGpuKernelMod::func_list_ = {{KernelAttr()
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeFloat32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeFloat32)
                                                         .AddOutputAttr(kNumberTypeInt32)
                                                         .AddOutputAttr(kNumberTypeInt32)
                                                         .AddOutputAttr(kNumberTypeInt32)
                                                         .AddOutputAttr(kNumberTypeInt32)
                                                         .AddOutputAttr(kNumberTypeFloat32),
                                                       &SparseMatrixSparseMatMulGpuKernelMod::LaunchKernel<float>}};

std::vector<KernelAttr> SparseMatrixSparseMatMulGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseMatrixSparseMatMulFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseMatrixSparseMatMul, SparseMatrixSparseMatMulGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
