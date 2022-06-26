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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_split_impl.cuh"
#include <algorithm>
#include "plugin/device/cpu/kernel/nnacl/op_base.h"


static inline int GetSliceIndex(const int dim, const int split_size, const int residual) {
  if (residual == 0) return dim / split_size;
  const int offset = residual * (split_size + 1);
  if (dim < offset) {
    return dim / (split_size + 1);
  } else {
    return residual + ((dim - offset) / split_size);
  }
}

static inline int GetDimensionInSlice(const int dim, const int split_size, const int residual) {
  if (residual == 0) return dim % split_size;
  const int offset = residual * (split_size + 1);
  if (dim < offset) {
    return dim % (split_size + 1);
  } else {
    return (dim - offset) % split_size;
  }
}

static inline int GetSliceShape(const int slice_index, const int split_size, const int residual) {
  if (residual == 0) return split_size;
  if (slice_index < residual) {
    return split_size + 1;
  } else {
    return split_size;
  }
}
template <typename DataType, typename ShapeType, typename T>
__global__ void SparseSplitKernel(const DataType split_dim,
                                 const DataType num_split,

                                 const DataType in_indices_ptr,
                                 const DataType in_values_ptr,
                                 const DataType in_shape_ptr,

                                 const DataType in_indices_shape,
                                 const DataType in_values_shape,
                                 const DataType in_shape_shape,

                                 T** outputs,size_t input_nnz_, size_t output_nnz_,
                                 ) {
for (size_t input_nz = blockIdx.x * blockDim.x + threadIdx.x; input_nz <= input_nnz_; input_nz += blockDim.x * gridDim.x){


  Int64_matrix input_indices_t(
    in_indices_ptr, in_indices_dsize);
  T_flat input_values_t(
    in_values_ptr, in_values_dsize);
  Int64_flat input_shape_t(
    in_shape_ptr, in_shape_dsize);


  for (size_t i = 0; i < total; ++i) {
    const int dim = input_indices_t(i, split_dim);
    MS_EXCEPTION_IF_CHECK_FAIL(dim >= 0, "Split dim  must be greater than or equal to 0");
    int slice_index = GetSliceIndex(dim, split_size, residual);
    values_inserted_in_slice_index[i] = std::make_pair(slice_index, num_values[slice_index]++);
  }
  std::vector<std::vector<size_t>> infer_shape(output_num);
  std::vector<TypeId> infer_type(output_num);
  for (int i = 0; i < num_split; ++i) {
    auto out_indices_ptr = reinterpret_cast<int64_t *>(outputs[i]->addr);
    auto out_values_ptr = reinterpret_cast<T *>(outputs[num_split + i]->addr);
    auto out_shape_ptr = reinterpret_cast<int64_t *>(outputs[num_split * 2 + i]->addr);

    Eigen::DSizes<Eigen::DenseIndex, 2> out_indices_dsize(num_values[i], num_dim);
    Eigen::DSizes<Eigen::DenseIndex, 1> out_values_dsize(num_values[i]);
    Eigen::DSizes<Eigen::DenseIndex, 1> out_shape_dsize(num_dim);

    Int64_matrix out_indice_mat(
      out_indices_ptr, out_indices_dsize);
    T_flat out_value_flat(
      out_values_ptr, out_values_dsize);
    Int64_flat out_shape_flat(
      out_shape_ptr, out_shape_dsize);

    infer_shape[i] = {LongToSize(num_values[i]), IntToSize(num_dim)};
    infer_shape[num_split + i] = {LongToSize(num_values[i])};
    infer_shape[num_split * 2 + i] = {IntToSize(num_dim)};

    std::copy(in_shape_ptr, in_shape_ptr + num_dim, out_indices_ptr);
    const int size = GetSliceShape(i, split_size, residual);
    out_shape_flat(split_dim) = size;

    output_indices_t.emplace_back(out_indice_mat)
    output_values_t.emplace_back(out_value_flat);
    output_shapes_t.emplace_back(out_shape_flat);

  for (size_t i = 0; i < total; ++i) {
    const int64_t slice_index = values_inserted_in_slice_index[i].first;
    const int64_t slice_dim = values_inserted_in_slice_index[i].second;
    output_values_t[slice_index](slice_dim) = input_values_t(i);
    for (int j = 0; j < num_dim; ++j) {
      const int64_t original_dim = input_indices_t(i, j);
      MS_EXCEPTION_IF_CHECK_FAIL(original_dim >= 0, "Split original_dim must be greater than or equal to 0");
      output_indices_t[input_nz] =
        (j == split_dim) ? GetDimensionInSlice(original_dim, split_size, residual) : original_dim;
    }
  }
  }



template <typename DataType, typename IndexType>
CUDA_LIB_EXPORT void SparseSplit(const DataType split_dim,
                                 const DataType num_split,

                                 const DataType in_indices_ptr,
                                 const DataType in_values_ptr,
                                 const DataType in_shape_ptr,

                                 const DataType in_indices_shape,
                                 const DataType in_values_shape,
                                 const DataType in_shape_shape,
                                 T** outputs,cudaStream_t cuda_stream) {
  int threads_per_block = CUDA_THREADS(device_id);
  unsigned int grid_num = UP_DIV(input_nnz_ + 1, threads_per_block);
  SparseSliceGradKernel<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    split_dim, num_split, in_indices_ptr, in_values_ptr, in_shape_ptr,
    in_indices_shape,in_values_shape,in_shape_shape,outputs);
}

std::vector<std::tuple<KernelAttr, SparseSplitGPUKernelMod::SparseSplitFunc, SparseSplitGPUKernelMod::InitIOFunc>>
  SparseSplitGPUKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt8)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<int8_t>, &SparseSplitGPUKernelMod::InitIOSize<int8_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt8)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<uint8_t>, &SparseSplitGPUKernelMod::InitIOSize<uint8_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<int16_t>, &SparseSplitGPUKernelMod::InitIOSize<int16_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<uint16_t>, &SparseSplitGPUKernelMod::InitIOSize<uint16_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<int32_t>, &SparseSplitGPUKernelMod::InitIOSize<int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<uint32_t>, &SparseSplitGPUKernelMod::InitIOSize<uint32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<int64_t>, &SparseSplitGPUKernelMod::InitIOSize<int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<uint64_t>, &SparseSplitGPUKernelMod::InitIOSize<uint64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<Eigen::half>, &SparseSplitGPUKernelMod::InitIOSize<Eigen::half>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<float>, &SparseSplitGPUKernelMod::InitIOSize<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<double>, &SparseSplitGPUKernelMod::InitIOSize<double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeBool)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeBool)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<bool>, &SparseSplitGPUKernelMod::InitIOSize<bool>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeComplex64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<std::complex<float>>,
     &SparseSplitGPUKernelMod::InitIOSize<std::complex<float>>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex128)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitGPUKernelMod::LaunchKernel<std::complex<double>>,
     &SparseSplitGPUKernelMod::InitIOSize<std::complex<double>>}};
