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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/tensor_scatter_arithmetic.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T, typename S>
__global__ void TensorScatterUpdateKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                          const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                          const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      output[write_index] = update[read_index];
    }
  }
}

template <typename T, typename S>
__global__ void TensorScatterMinKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                       const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                       const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      (void)MsAtomicMin(&output[write_index], update[read_index]);
    }
  }
}

template <typename T, typename S>
__global__ void TensorScatterMaxKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                       const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                       const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      (void)MsAtomicMax(&output[write_index], update[read_index]);
    }
  }
}

template <typename T, typename S>
__global__ void TensorScatterAddKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                       const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                       const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      (void)MsAtomicAdd(&output[write_index], update[read_index]);
    }
  }
}

template <typename T, typename S>
__global__ void TensorScatterSubKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                       const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                       const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      (void)MsAtomicSub(&output[write_index], update[read_index]);
    }
  }
}

template <typename T, typename S>
__global__ void TensorScatterMulKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                       const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                       const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      (void)MsAtomicMul(&output[write_index], update[read_index]);
    }
  }
}

template <typename T, typename S>
__global__ void TensorScatterDivKernel(T *input, S *indices, T *update, T *output, const size_t block_size,
                                       const size_t input_size, const size_t output_size, const size_t indices_dim_0,
                                       const size_t indices_dim_1, S *indices_stride, S *work_shape) {
  int i, j;
  for (size_t read_index = blockIdx.x * blockDim.x + threadIdx.x; read_index < input_size;
       read_index += blockDim.x * gridDim.x) {
    size_t write_index = 0;
    bool out_bound = false;

    i = static_cast<int>(read_index / block_size);
    j = static_cast<int>(read_index % block_size);

    for (size_t k = 0; k < indices_dim_1; k++) {
      S indices_i = indices[i * indices_dim_1 + k];
      out_bound |= indices_i >= work_shape[k];
      out_bound |= indices_i < 0;
      write_index += indices_i * indices_stride[k];
    }
    write_index += j;
    out_bound |= write_index >= output_size;
    if (!out_bound) {
      (void)MsAtomicDiv(&output[write_index], update[read_index]);
    }
  }
}

template <typename T, typename S>
void TensorScatterArithmetic(const enum TensorScatterArithmeticFunctionType &func_type, T *input, S *indices, T *update,
                             T *output, const size_t &block_size, const size_t &input_size, const size_t &output_size,
                             const size_t &indices_dim_0, const size_t &indices_dim_1, S *indices_stride, S *work_shape,
                             uint32_t device_id, cudaStream_t stream) {
  switch (func_type) {
    case TENSOR_SCATTER_FUNC_UPDATE:
      return TensorScatterUpdateKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    case TENSOR_SCATTER_FUNC_MIN:
      return TensorScatterMinKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    case TENSOR_SCATTER_FUNC_MAX:
      return TensorScatterMaxKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    case TENSOR_SCATTER_FUNC_ADD:
      return TensorScatterAddKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    case TENSOR_SCATTER_FUNC_SUB:
      return TensorScatterSubKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    case TENSOR_SCATTER_FUNC_MUL:
      return TensorScatterMulKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    case TENSOR_SCATTER_FUNC_DIV:
      return TensorScatterDivKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
        input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1,
        indices_stride, work_shape);
    default:
      break;
  }
}

template <typename T, typename S>
void CallTensorScatterUpdate(T *input, S *indices, T *update, T *output, const size_t &block_size,
                             const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0,
                             const size_t &indices_dim_1, S *indices_stride, S *work_shape, uint32_t device_id,
                             cudaStream_t stream) {
  TensorScatterUpdateKernel<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, stream>>>(
    input, indices, update, output, block_size, input_size, output_size, indices_dim_0, indices_dim_1, indices_stride,
    work_shape);
}

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<half, int>(half *input, int *indices, half *update, half *output,
                                                                 const size_t &block_size, const size_t &input_size,
                                                                 const size_t &output_size, const size_t &indices_dim_0,
                                                                 const size_t &indices_dim_1, int *indices_stride,
                                                                 int *work_shape, uint32_t device_id,
                                                                 cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<float, int>(
  float *input, int *indices, float *update, float *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<double, int>(
  double *input, int *indices, double *update, double *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<char, int>(char *input, int *indices, char *update, char *output,
                                                                 const size_t &block_size, const size_t &input_size,
                                                                 const size_t &output_size, const size_t &indices_dim_0,
                                                                 const size_t &indices_dim_1, int *indices_stride,
                                                                 int *work_shape, uint32_t device_id,
                                                                 cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<unsigned char, int>(
  unsigned char *input, int *indices, unsigned char *update, unsigned char *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int *indices_stride, int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<int16_t, int>(
  int16_t *input, int *indices, int16_t *update, int16_t *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<uint16_t, int>(
  uint16_t *input, int *indices, uint16_t *update, uint16_t *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<int, int>(int *input, int *indices, int *update, int *output,
                                                                const size_t &block_size, const size_t &input_size,
                                                                const size_t &output_size, const size_t &indices_dim_0,
                                                                const size_t &indices_dim_1, int *indices_stride,
                                                                int *work_shape, uint32_t device_id,
                                                                cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<uint32_t, int>(
  uint32_t *input, int *indices, uint32_t *update, uint32_t *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<int64_t, int>(
  int64_t *input, int *indices, int64_t *update, int64_t *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<uint64_t, int>(
  uint64_t *input, int *indices, uint64_t *update, uint64_t *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int *indices_stride,
  int *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<bool, int>(bool *input, int *indices, bool *update, bool *output,
                                                                 const size_t &block_size, const size_t &input_size,
                                                                 const size_t &output_size, const size_t &indices_dim_0,
                                                                 const size_t &indices_dim_1, int *indices_stride,
                                                                 int *work_shape, uint32_t device_id,
                                                                 cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<half, int64_t>(
  half *input, int64_t *indices, half *update, half *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int64_t *indices_stride,
  int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<float, int64_t>(
  float *input, int64_t *indices, float *update, float *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int64_t *indices_stride,
  int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<double, int64_t>(
  double *input, int64_t *indices, double *update, double *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int64_t *indices_stride,
  int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<char, int64_t>(
  char *input, int64_t *indices, char *update, char *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int64_t *indices_stride,
  int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<unsigned char, int64_t>(
  unsigned char *input, int64_t *indices, unsigned char *update, unsigned char *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<int16_t, int64_t>(
  int16_t *input, int64_t *indices, int16_t *update, int16_t *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<uint16_t, int64_t>(
  uint16_t *input, int64_t *indices, uint16_t *update, uint16_t *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<int, int64_t>(
  int *input, int64_t *indices, int *update, int *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int64_t *indices_stride,
  int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<uint32_t, int64_t>(
  uint32_t *input, int64_t *indices, uint32_t *update, uint32_t *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<int64_t, int64_t>(
  int64_t *input, int64_t *indices, int64_t *update, int64_t *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<uint64_t, int64_t>(
  uint64_t *input, int64_t *indices, uint64_t *update, uint64_t *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<bool, int64_t>(
  bool *input, int64_t *indices, bool *update, bool *output, const size_t &block_size, const size_t &input_size,
  const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1, int64_t *indices_stride,
  int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<cuComplex, int64_t>(
  cuComplex *input, int64_t *indices, cuComplex *update, cuComplex *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CallTensorScatterUpdate<cuDoubleComplex, int64_t>(
  cuDoubleComplex *input, int64_t *indices, cuDoubleComplex *update, cuDoubleComplex *output, const size_t &block_size,
  const size_t &input_size, const size_t &output_size, const size_t &indices_dim_0, const size_t &indices_dim_1,
  int64_t *indices_stride, int64_t *work_shape, uint32_t device_id, cudaStream_t stream);