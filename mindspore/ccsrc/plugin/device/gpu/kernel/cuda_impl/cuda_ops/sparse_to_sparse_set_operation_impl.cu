#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_to_sparse_set_operation_impl.cuh"
#include <thrust/adjacent_difference.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/set_operations.h>
#include <thrust/execution_policy.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <algorithm>


template <typename S>
__global__ void SparseToDense(const int64_t *indices, const S *vals, const int num_elems, const int num_vals,
                              const int64_t *output_shape, const int ndims, S *output) {
  for (size_t ops = blockIdx.x * blockDim.x + threadIdx.x; ops < num_elems; ops += blockDim.x * gridDim.x) {
    int64_t output_idx = indices[ops * ndims + ndims - 1];
    int64_t strides = 1;
    for (int i = ndims - 2; i >= 0; i--) {
      strides *= output_shape[i + 1];
      output_idx += indices[ops * ndims + i] * strides;
    }
    // If num_vals == 1, broadcast the scalar to the positions for non-zeros.
    output[output_idx] = vals[(num_vals == 1) ? 0 : ops];
  }
  __syncthreads();
  return;
}

template <typename S>
void CallSparseToDense1(const int64_t *indices, const S *vals, const int num_elems, const int num_vals,
                       const int64_t *output_shape, const int ndims, S *output, const uint32_t &device_id,
                       cudaStream_t cuda_stream) {
  SparseToDense<<<CUDA_BLOCKS(device_id, num_elems), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    indices, vals, num_elems, num_vals, output_shape, ndims, output);
  return;
}

struct print_functor
{
  __host__ __device__
  void operator()(int val)
  {
      printf("%d ", int(val));
  }
};

template <typename S>
__global__ void IndicesAndValue(S *y_values_ptr, int64_t *y_indices_ptr, int64_t exist_length,
                                int64_t * group_indices_d, S * intermediate_res, size_t dims_number,
                                size_t length) {
  for (size_t res_i = blockIdx.x * blockDim.x + threadIdx.x; res_i < length; res_i += blockDim.x * gridDim.x) {
    for (size_t i = 0; i < dims_number - 1; i++) {
      y_indices_ptr[(res_i + exist_length) * dims_number + i] = group_indices_d[i];
    }
    y_indices_ptr[(res_i + exist_length) * dims_number + dims_number - 1] = res_i;
    y_values_ptr[res_i + exist_length] = intermediate_res[res_i];
  }
}

__global__ void ShapeOutput(int64_t *y_shape_ptr, size_t *shapes, size_t dims_number, int64_t max_length) {
  for (size_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < dims_number; dim += blockDim.x * gridDim.x) {
    y_shape_ptr[dim] = shapes[dim];
  }
}


__global__ void ShapeOutputLast(int64_t *y_shape_ptr, size_t dims_number, int64_t max_length) {
  y_shape_ptr[dims_number] = max_length;
}

__global__ void GroupIndices(int64_t *group_indices_d, size_t *shapes, size_t dims_number, size_t Quotient) {
  for (int64_t group_indice = (dims_number - 2); group_indice >= 0; group_indice--) {
    group_indices_d[group_indice] = Quotient % shapes[group_indice];
    Quotient = Quotient / shapes[group_indice];
  }
}

template <typename S>
int64_t CalSparseToSparseSetOperation(S *x_1_ptr,  S *x_2_ptr, int64_t *y_indices_ptr, S *y_values_ptr,
                                    int64_t *y_shape_ptr, size_t groupshape, S * intermediate_res,
                                    size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
                                    size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id,
                                    cudaStream_t cuda_stream) {
  printf("SparseToSparseSetOperation start.\n"); 
  printf("a_last_dim: %d\n", int(x_1_last_dim));
  printf("b_last_dim: %d\n", int(x_2_last_dim));
  printf("dims_number: %d\n", int(dims_number));
  printf("set_operation is %d\n",int(set_operation));
  auto policy = thrust::cuda::par.on(cuda_stream);
  int64_t exist_length = 0;
  int64_t max_length = 0;
  thrust::device_ptr<S> res_end;
  thrust::device_ptr<S> unique_set1_end;
  thrust::device_ptr<S> unique_set2_end;
  int64_t length;
  size_t set_1_length;
  size_t set_2_length;
  for (size_t i_group = 0; i_group < groupshape; i_group++) {
    length = 0;
    printf("sort start.\n"); 
    thrust::sort(policy,
                 thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                 thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + x_1_last_dim);
    thrust::sort(policy,
                 thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                 thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + x_2_last_dim);
    printf("sort end.\n"); 
    printf("unique start.\n");
    unique_set1_end = thrust::unique(policy,
                 thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                 thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + x_1_last_dim);
    set_1_length = unique_set1_end - thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim);
    unique_set2_end = thrust::unique(policy,
                 thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                 thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + x_2_last_dim);
    set_2_length = unique_set2_end - thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim);
    printf("unique end.\n");
    printf("set_1_length: %d\n", int(set_1_length));
    printf("set_2_length: %d\n", int(set_2_length));   

    switch (set_operation) {
      case 0:
        res_end = thrust::set_difference(policy,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + set_1_length,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + set_2_length,
                               thrust::device_pointer_cast(intermediate_res));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res;
        break;
      case 1:
        res_end = thrust::set_difference(policy,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + set_2_length,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + set_1_length,
                               thrust::device_pointer_cast(intermediate_res));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res;
        break;
      case 2:
        res_end = thrust::set_intersection(policy,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + set_2_length,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + set_1_length,
                               thrust::device_pointer_cast(intermediate_res));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res;
        break;
      case 3:
        res_end = thrust::set_union(policy,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + set_2_length,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + set_1_length,
                               thrust::device_pointer_cast(intermediate_res));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res;
    }
    if (length > max_length) max_length = length;
    GroupIndices<<<1, 1, 0, cuda_stream>>>(group_indices_d, shapes, dims_number, i_group);

    IndicesAndValue<<<CUDA_BLOCKS(device_id, length), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      y_values_ptr, y_indices_ptr, exist_length, group_indices_d, intermediate_res, dims_number, length);
      exist_length += length;
  }
    printf("max_length: %d\n", int(max_length));
  
    ShapeOutput<<<CUDA_BLOCKS(device_id, (dims_number - 1)), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      y_shape_ptr, shapes, (dims_number - 1), max_length);
    ShapeOutputLast<<<1, 1, 0, cuda_stream>>>(
      y_shape_ptr, (dims_number - 1), max_length);
    return exist_length;
}



template CUDA_LIB_EXPORT void CallSparseToDense1<int8_t>(const int64_t *indices, const int8_t *vals,
                                                               const int num_elems, const int num_vals,
                                                               const int64_t *output_shape, const int ndims,
                                                               int8_t *output, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CallSparseToDense1<int16_t>(const int64_t *indices, const int16_t *vals,
                                                                 const int num_elems, const int num_vals,
                                                                 const int64_t *output_shape, const int ndims,
                                                                 int16_t *output, const uint32_t &device_id,
                                                                 cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CallSparseToDense1<int32_t>(const int64_t *indices, const int32_t *vals,
                                                                  const int num_elems, const int num_vals,
                                                                  const int64_t *output_shape, const int ndims,
                                                                  int32_t *output, const uint32_t &device_id,
                                                                  cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CallSparseToDense1<int64_t>(const int64_t *indices, const int64_t *vals,
                                                                  const int num_elems, const int num_vals,
                                                                  const int64_t *output_shape, const int ndims,
                                                                  int64_t *output, const uint32_t &device_id,
                                                                  cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CallSparseToDense1<uint8_t>(const int64_t *indices, const uint8_t *vals,
                                                                  const int num_elems, const int num_vals,
                                                                  const int64_t *output_shape, const int ndims,
                                                                  uint8_t *output, const uint32_t &device_id,
                                                                  cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CallSparseToDense1<uint16_t>(const int64_t *indices, const uint16_t *vals,
                                                                   const int num_elems, const int num_vals,
                                                                   const int64_t *output_shape, const int ndims,
                                                                   uint16_t *output, const uint32_t &device_id,
                                                                   cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation<int8_t>(
  int8_t *x_1_ptr,  int8_t *x_2_ptr, int64_t *y_indices_ptr, int8_t *y_values_ptr,
  int64_t *y_shape_ptr, size_t groupshape, int8_t * intermediate_res, size_t set_operation,
  int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation<int16_t>(
  int16_t *x_1_ptr,  int16_t *x_2_ptr, int64_t *y_indices_ptr, int16_t *y_values_ptr,
  int64_t *y_shape_ptr, size_t groupshape, int16_t * intermediate_res, size_t set_operation,
  int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation<int32_t>(
  int32_t *x_1_ptr,  int32_t *x_2_ptr, int64_t *y_indices_ptr, int32_t *y_values_ptr,
  int64_t *y_shape_ptr, size_t groupshape, int32_t * intermediate_res, size_t set_operation,
  int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation<int64_t>(
  int64_t *x_1_ptr,  int64_t *x_2_ptr, int64_t *y_indices_ptr, int64_t *y_values_ptr,
  int64_t *y_shape_ptr, size_t groupshape, int64_t * intermediate_res, size_t set_operation,
  int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation<uint8_t>(
  uint8_t *x_1_ptr,  uint8_t *x_2_ptr, int64_t *y_indices_ptr, uint8_t *y_values_ptr,
  int64_t *y_shape_ptr, size_t groupshape, uint8_t * intermediate_res, size_t set_operation,
  int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation<uint16_t>(
  uint16_t *x_1_ptr,  uint16_t *x_2_ptr, int64_t *y_indices_ptr, uint16_t *y_values_ptr,
  int64_t *y_shape_ptr, size_t groupshape, uint16_t * intermediate_res, size_t set_operation,
  int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
