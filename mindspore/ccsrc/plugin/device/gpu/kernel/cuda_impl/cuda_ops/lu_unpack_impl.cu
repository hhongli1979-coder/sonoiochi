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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/lu_unpack_impl.cuh"

// template <typename T>
// __global__ void InitEyeAux(T *p_eye_aux, const int64_t LU_data_dim1) {
//   T num = static_cast<T>(0.0);
//   for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x;
//        pos < LU_data_dim1 * LU_data_dim1; pos += gridDim.x * blockDim.x) {
//     p_eye_aux[pos] = num;
//   }
//   return;
// }

// template <typename T>
// void InitEye(T *p_eye_aux, const int64_t LU_data_dim1,
//                 const uint32_t &device_id, cudaStream_t cuda_stream) {
//   InitEyeAux<<<CUDA_BLOCKS(device_id, LU_data_dim1 * LU_data_dim1),
//                CUDA_THREADS(device_id), 0, cuda_stream>>>(p_eye_aux, LU_data_dim1);

//   return;
// }

// template <typename T>
// __global__ void CalEyeAux(T *p_eye_aux, const int64_t LU_data_dim1) {
//   T num = static_cast<T>(1.0);
//   for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x;
//        pos < LU_data_dim1; pos += gridDim.x * blockDim.x) {
//     *(p_eye_aux + (LU_data_dim1 + 1) * pos) = num;
//   }
//   return;
// }

// template <typename T>
// void CalEye(T *p_eye_aux, const int64_t LU_data_dim1, const uint32_t &device_id, cudaStream_t cuda_stream) {
//   CalEyeAux<<<CUDA_BLOCKS(device_id, LU_data_dim1), CUDA_THREADS(device_id), 0, cuda_stream>>>(p_eye_aux, LU_data_dim1);
//   return;
// }

// template <typename T>
// __global__ void TriuBlock(T *MiddlePtr, T *U_ptr, const int64_t matrix_size, const int64_t matrix_width,
//                      const int64_t matrix_height, const int64_t U_stride, const size_t p_size) {
//   using MatrixMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
//   for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < p_size; pos += gridDim.x * blockDim.x) {
//     MatrixMap MiddleData(MiddlePtr + pos * matrix_size, matrix_width, matrix_height);
//     MatrixMap(reinterpret_cast<T *>(U_ptr) + pos * U_stride, matrix_height,
//               matrix_height) = MiddleData.block(0, 0, matrix_height, matrix_height);
//   }
//   return;
// }

// template <typename T>
// void CalTriuBlock(const int64_t batch_num, T *MiddlePtr, T *U_ptr, const int64_t matrix_size,
//             const int64_t matrix_width, const int64_t matrix_height, const int64_t U_stride,
//             const uint32_t &device_id, cudaStream_t cuda_stream) {
//   TriuBlock<<<CUDA_BLOCKS(device_id, batch_num), CUDA_THREADS(device_id), 0,
//          cuda_stream>>>(MiddlePtr, U_ptr, matrix_size, matrix_width, matrix_height, U_stride, batch_num);
//   return;
// }

// template <typename T>
// __global__ void TrilBlock(T *MiddlePtr, T *L_ptr, const int64_t matrix_size, const int64_t matrix_width,
//                      const int64_t matrix_height, const int64_t L_stride, const size_t p_size) {
//   using MatrixMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
//   for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < p_size; pos += gridDim.x * blockDim.x) {
//     MatrixMap MiddleData(MiddlePtr + pos * matrix_size, matrix_width, matrix_height);
//     MatrixMap(reinterpret_cast<T *>(L_ptr) + pos * L_stride, matrix_width,
//               matrix_width) = MiddleData.block(0, 0, matrix_width, matrix_width);
//   }
//   return;
// }

// template <typename T>
// void CalTrilBlock(const int64_t batch_num, T *MiddlePtr, T *L_ptr, const int64_t matrix_size,
//             const int64_t matrix_width, const int64_t matrix_height, const int64_t L_stride,
//             const uint32_t &device_id, cudaStream_t cuda_stream) {
//   TrilBlock<<<CUDA_BLOCKS(device_id, batch_num), CUDA_THREADS(device_id), 0,
//          cuda_stream>>>(MiddlePtr, L_ptr, matrix_size, matrix_width, matrix_height, L_stride, batch_num);
//   return;
// }

// template <typename T>
// __global__ void TrilAux(const size_t size, const T *input, const int diagonal,
//                         const int64_t matrix_row, const int64_t matrix_col, T *output) {
//   for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
//     int matrix_size = matrix_row * matrix_col;
//     int row = pos % matrix_size / matrix_col;
//     int col = pos % matrix_size % matrix_col;
//     if (row + diagonal == col) output[pos] = static_cast<T>(1.0);
//     if (row + diagonal > col) output[pos] = input[pos];
//     if (row + diagonal < col) output[pos] = static_cast<T>(0.0);
//   }
//   return;
// }

// template <typename T>
// void CalTrilAux(const size_t size, const T *input, const int diagonal, const int64_t matrix_row,
//                 const int64_t matrix_col, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
//   TrilAux<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, diagonal, matrix_row,
//                                                                                      matrix_col, output);
//   return;
// }


template <typename T>
__global__ void TriuAux(const size_t size, const T *input, const int64_t out_row, const int64_t out_col,
                        const int64_t LU_row, const int64_t LU_col, T *output) {
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    int64_t out_matrix_size = out_row * out_col;
    int64_t in_matrix_size = LU_row * LU_col;

    int64_t idx_row = pos % out_matrix_size / out_col;
    int64_t idx_col = pos % out_matrix_size % out_col;

    if (out_row <= out_col) {
        int64_t batch = pos / out_matrix_size;
        int64_t in_pos = batch_size * out_matrix_size + idx_row * LU_col + idx_col; 
        output[pos] = input[in_pos]; 
    }
    else output[pos] = static_cast<T>(0.0);
  }
  return;
}
template <typename T>
void CalTriuAux(const size_t size, const T *input, const int64_t out_row, const int64_t out_col,
                const int64_t LU_row, const int64_t LU_col, T *output,
                const uint32_t &device_id, cudaStream_t cuda_stream) {
  TriuAux<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, out_row, out_col, 
                                                                                     LU_row, LU_col, output);
  return;
}



template <typename T>
__global__ void TrilAux(const size_t size, const T *input, const int64_t out_row, const int64_t out_col,
                        const int64_t LU_row, const int64_t LU_col, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    int64_t out_matrix_size = out_row * out_col;
    int64_t in_matrix_size = LU_row * LU_col;

    int64_t idx_row = pos % out_matrix_size / out_col;
    int64_t idx_col = pos % out_matrix_size % out_col;

    if (out_row == out_col) {
        output[pos] = static_cast<T>(1.0);
    }
    else if (out_row > out_col) {
        int64_t batch = pos / out_matrix_size;
        int64_t in_pos = batch_size * out_matrix_size + idx_row * LU_col + idx_col; 
        output[pos] = input[in_pos]; 
    }
    else output[pos] = static_cast<T>(0.0);
  }
  return;
}
template <typename T>
void CalTrilAux(const size_t size, const T *input, const int64_t out_row, const int64_t out_col,
                const int64_t LU_row, const int64_t LU_col, T *output,
                const uint32_t &device_id, cudaStream_t cuda_stream) {
  TrilAux<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, out_row, out_col, 
                                                                                     LU_row, LU_col, output);
  return;
}



template <typename S>
__global__ void InitOrder(const size_t p_size, const int64_t LU_data_dim1, S *final_order) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < p_size; pos += gridDim.x * blockDim.x) {
    final_order[pos] = pos % LU_data_dim1;
  }
}
template <typename S>
__global__ void SwapOrder(const size_t p_size, const int64_t LU_data_dim1, S *final_order) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < p_size; pos += gridDim.x * blockDim.x) {
    for (T_pivots idx = 0; idx < LU_pivots_dim; ++idx) {
      int64_t perm_pivots_id = LU_pivots_working_ptr[idx] - 1;
      S tmp = final_order[pos * LU_data_dim1 + idx];
      final_order[pos * LU_data_dim1 + idx] = final_order[pos * LU_data_dim1 + perm_pivots_id];
      final_order[pos * LU_data_dim1 + perm_pivots_id] = tmp;
    }
  }
}
template <typename T, typename S>
__global__ void AssignEyeValue(const size_t p_size, const size_t LU_data_dim1, S *order, T *pivots_ptr) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < p_size * LU_data_dim1; pos += gridDim.x * blockDim.x) {
    //  Index_select
    size_t width = LU_data_dim1;
    size_t height = LU_data_dim1;
    size_t row_start = (pos / LU_data_dim1 * LU_data_dim1 + final_order[pos]) * LU_data_dim1;
    size_t pivots_start = (pos / LU_data_dim1 * LU_data_dim1 + final_order[pos]) * LU_data_dim1;
    size_t eye_idx = pos % LU_data_dim1;
    *(pivots_ptr + row_start + eye_idx) = static_cast<T>(1);
  }
  return;
}
template <typename T, typename S>
void TransposeEyeMatrix(T_pivots *LU_pivots_ptr, T *pivots_ptr, T *p_eye, S *final_order,
                        const size_t LU_data_size, const int64_t batch_num, const int64_t LU_pivots_stride,
                        const int64_t LU_data_dim1, const int64_t LU_pivots_dim, const int64_t pivots_stride,
                        const uint32_t &device_id, cudaStream_t cuda_stream) {
  InitOrder<<<CUDA_BLOCKS(device_id, batch_num * LU_data_dim1), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    batch_num, LU_data_dim1, final_order);

  SwapOrder<<<CUDA_BLOCKS(device_id, batch_num), CUDA_THREADS(device_id), 0, cuda_stream>>>(batch_num, LU_data_dim1,
                                                                                            p_eye, final_order);

  AssignEyeValue<<<CUDA_BLOCKS(device_id, batch_num * LU_data_dim1), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    batch_num, LU_data_dim1, final_order, pivots_ptr);
  return;
}



// template <typename T, typename S>
// __global__ void IndexSelect(S *LU_pivots_ptr, T *pivots_ptr, T *p_eye, S *final_order,
//                      const size_t p_size, const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                      const int64_t LU_pivots_dim, const int64_t pivots_stride) {
//   for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < p_size; pos += gridDim.x * blockDim.x) {
//     T_pivots *LU_pivots_working_ptr = LU_pivots_ptr + pos * LU_pivots_stride;
//     for (int i = 0; i < LU_data_dim1; i++) {
//       final_order[pos * LU_data_dim1 + i] = T_pivots(i);
//     }

//     // Swap
//     for (T_pivots idx = 0; idx < LU_pivots_dim; ++idx) {
//       int64_t perm_pivots_id = LU_pivots_working_ptr[idx] - 1;
//       T_pivots tmp = final_order[pos * LU_data_dim1 + idx];
//       final_order[pos * LU_data_dim1 + idx] = final_order[pos * LU_data_dim1 + perm_pivots_id];
//       final_order[pos * LU_data_dim1 + perm_pivots_id] = tmp;
//     }

    
//     //  Index_select
//     int64_t inner_size = LU_data_dim1;
//     int64_t slice_size = inner_size * sizeof(T_data);
//     for (int64_t j = 0; j < LU_data_dim1; ++j) {
//       auto params_idx = final_order[pos * LU_data_dim1 + j] * inner_size;
//       auto out_idx = j * inner_size;
//       // memcpy(pivots_ptr + pos * pivots_stride + out_idx, p_eye + params_idx, slice_size);
//       memcpy(pivots_ptr + pos * pivots_stride + params_idx, p_eye + out_idx, slice_size);
//     }
//   }
//   return;
// }

// template <typename T, typename S>
// void CalIndexSelect(S * LU_pivots_ptr, T *pivots_ptr, T *p_eye, S *final_order,
//              const size_t LU_data_size, const int64_t batch_num, const int64_t LU_pivots_stride,
//              const int64_t LU_data_dim1, const int64_t LU_pivots_dim, const int64_t pivots_stride,
//              const uint32_t &device_id, cudaStream_t cuda_stream) {
//   IndexSelect<<<CUDA_BLOCKS(device_id, batch_num), CUDA_THREADS(device_id), 0,
//          cuda_stream>>>(LU_pivots_ptr, pivots_ptr, p_eye, final_order, batch_num,
//                         LU_pivots_stride, LU_data_dim1, LU_pivots_dim, pivots_stride);
//   return;
// }



// template
// CUDA_LIB_EXPORT void InitEye<int8_t>(int8_t *p_eye_aux, const int64_t LU_data_dim1,
//                                         const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void InitEye<int16_t>(int16_t *p_eye_aux, const int64_t LU_data_dim1,
//                                          const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void InitEye<int>(int *p_eye_aux, const int64_t LU_data_dim1,
//                                      const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void InitEye<int64_t>(int64_t *p_eye_aux, const int64_t LU_data_dim1,
//                                          const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void InitEye<half>(half *p_eye_aux, const int64_t LU_data_dim1,
//                                       const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void InitEye<float>(float *p_eye_aux, const int64_t LU_data_dim1,
//                                        const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void InitEye<double>(double *p_eye_aux, const int64_t LU_data_dim1,
//                                         const uint32_t &device_id, cudaStream_t cuda_stream);

// template
// CUDA_LIB_EXPORT void CalEye<int8_t>(int8_t *p_eye_aux, const int64_t LU_data_dim1,
//                                         const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalEye<int16_t>(int16_t *p_eye_aux, const int64_t LU_data_dim1,
//                                          const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalEye<int>(int *p_eye_aux, const int64_t LU_data_dim1,
//                                      const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalEye<int64_t>(int64_t *p_eye_aux, const int64_t LU_data_dim1,
//                                          const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalEye<half>(half *p_eye_aux, const int64_t LU_data_dim1,
//                                       const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalEye<float>(float *p_eye_aux, const int64_t LU_data_dim1,
//                                        const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalEye<double>(double *p_eye_aux, const int64_t LU_data_dim1,
//                                         const uint32_t &device_id, cudaStream_t cuda_stream);

// template
// CUDA_LIB_EXPORT void CalTriuBlock<int8_t>(const int64_t batch_num, int8_t *MiddlePtr, int8_t *U_ptr,
//                                      const int64_t matrix_size, const int64_t matrix_width,
//                                      const int64_t matrix_height, const int64_t U_stride,
//                                      const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTriuBlock<int16_t>(const int64_t batch_num, int16_t *MiddlePtr, int16_t *U_ptr,
//                                       const int64_t matrix_size, const int64_t matrix_width,
//                                       const int64_t matrix_height, const int64_t U_stride,
//                                       const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTriuBlock<int>(const int64_t batch_num, int *MiddlePtr, int *U_ptr,
//                                   const int64_t matrix_size, const int64_t matrix_width,
//                                   const int64_t matrix_height, const int64_t U_stride,
//                                   const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTriuBlock<int64_t>(const int64_t batch_num, int64_t *MiddlePtr, int64_t *U_ptr,
//                                       const int64_t matrix_size, const int64_t matrix_width,
//                                       const int64_t matrix_height, const int64_t U_stride,
//                                       const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTriuBlock<half>(const int64_t batch_num, half *MiddlePtr, half *U_ptr,
//                                    const int64_t matrix_size, const int64_t matrix_width,
//                                    const int64_t matrix_height, const int64_t U_stride,
//                                    const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTriuBlock<float>(const int64_t batch_num, float *MiddlePtr, float *U_ptr,
//                                     const int64_t matrix_size, const int64_t matrix_width,
//                                     const int64_t matrix_height, const int64_t U_stride,
//                                     const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTriuBlock<double>(const int64_t batch_num, double *MiddlePtr, double *U_ptr,
//                                      const int64_t matrix_size, const int64_t matrix_width,
//                                      const int64_t matrix_height, const int64_t U_stride,
//                                      const uint32_t &device_id, cudaStream_t cuda_stream);

// template
// CUDA_LIB_EXPORT void CalTrilBlock<int8_t>(const int64_t batch_num, int8_t *MiddlePtr, int8_t *L_ptr,
//                                      const int64_t matrix_size, const int64_t matrix_width,
//                                      const int64_t matrix_height, const int64_t L_stride,
//                                      const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTrilBlock<int16_t>(const int64_t batch_num, int16_t *MiddlePtr, int16_t *L_ptr,
//                                       const int64_t matrix_size, const int64_t matrix_width,
//                                       const int64_t matrix_height, const int64_t L_stride,
//                                       const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTrilBlock<int>(const int64_t batch_num, int *MiddlePtr, int *L_ptr,
//                                   const int64_t matrix_size, const int64_t matrix_width,
//                                   const int64_t matrix_height, const int64_t L_stride,
//                                   const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTrilBlock<int64_t>(const int64_t batch_num, int64_t *MiddlePtr, int64_t *L_ptr,
//                                       const int64_t matrix_size, const int64_t matrix_width,
//                                       const int64_t matrix_height, const int64_t L_stride,
//                                       const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTrilBlock<half>(const int64_t batch_num, half *MiddlePtr, half *L_ptr,
//                                    const int64_t matrix_size, const int64_t matrix_width,
//                                    const int64_t matrix_height, const int64_t L_stride,
//                                    const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTrilBlock<float>(const int64_t batch_num, float *MiddlePtr, float *L_ptr,
//                                     const int64_t matrix_size, const int64_t matrix_width,
//                                     const int64_t matrix_height, const int64_t L_stride,
//                                     const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalTrilBlock<double>(const int64_t batch_num, double *MiddlePtr, double *L_ptr,
//                                      const int64_t matrix_size, const int64_t matrix_width,
//                                      const int64_t matrix_height, const int64_t L_stride,
//                                      const uint32_t &device_id, cudaStream_t cuda_stream);





// template
// CUDA_LIB_EXPORT void CalIndexSelect<double, int64_t>(int64_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
//                                               int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim,  const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<double, int32_t>(int32_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
//                                               int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<double, int16_t>(int16_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
//                                               int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<double, int8_t>(int8_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
//                                              int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                              const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<double, uint8_t>(uint8_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
//                                               uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<float, int64_t>(int64_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
//                                              int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                              const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<float, int32_t>(int32_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
//                                              int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                              const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<float, int16_t>(int16_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
//                                              int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                              const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<float, int8_t>(int8_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
//                                             int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                             const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<float, uint8_t>(uint8_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
//                                              uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                              const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<half, int64_t>(int64_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
//                                             int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                             const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<half, int32_t>(int32_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
//                                             int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                             const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<half, int16_t>(int16_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
//                                             int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                             const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<half, int8_t>(int8_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
//                                            int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                            const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                            const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                            const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<half, uint8_t>(uint8_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
//                                             uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                             const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int64_t, int64_t>(int64_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
//                                                int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int64_t, int32_t>(int32_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
//                                                int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int64_t, int16_t>(int16_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
//                                                int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int64_t, int8_t>(int8_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
//                                               int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int64_t, uint8_t>(uint8_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
//                                                uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int32_t, int64_t>(int64_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
//                                                int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int32_t, int32_t>(int32_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
//                                                int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int32_t, int16_t>(int16_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
//                                                int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int32_t, int8_t>(int8_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
//                                               int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int32_t, uint8_t>(uint8_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
//                                                uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int16_t, int64_t>(int64_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
//                                                int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int16_t, int32_t>(int32_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
//                                                int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int16_t, int16_t>(int16_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
//                                                int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int16_t, int8_t>(int8_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
//                                               int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int16_t, uint8_t>(uint8_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
//                                                uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                                const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                                const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                                const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int8_t, int64_t>(int64_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
//                                               int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int8_t, int32_t>(int32_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
//                                               int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int8_t, int16_t>(int16_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
//                                               int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int8_t, int8_t>(int8_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
//                                              int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                              const uint32_t &device_id, cudaStream_t cuda_stream);
// template
// CUDA_LIB_EXPORT void CalIndexSelect<int8_t, uint8_t>(uint8_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
//                                               uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
//                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
//                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
//                                               const uint32_t &device_id, cudaStream_t cuda_stream);


template
CUDA_LIB_EXPORT void TransposeEyeMatrix<double, int64_t>(int64_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
                                              int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim,  const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<double, int32_t>(int32_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
                                              int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<double, int16_t>(int16_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
                                              int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<double, int8_t>(int8_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
                                             int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<double, uint8_t>(uint8_t * LU_pivots_ptr, double *pivots_ptr, double *p_eye,
                                              uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<float, int64_t>(int64_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
                                             int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<float, int32_t>(int32_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
                                             int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<float, int16_t>(int16_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
                                             int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<float, int8_t>(int8_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
                                            int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                            const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                            const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<float, uint8_t>(uint8_t * LU_pivots_ptr, float *pivots_ptr, float *p_eye,
                                             uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<half, int64_t>(int64_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
                                            int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                            const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                            const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<half, int32_t>(int32_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
                                            int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                            const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                            const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<half, int16_t>(int16_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
                                            int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                            const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                            const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<half, int8_t>(int8_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
                                           int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                           const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                           const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<half, uint8_t>(uint8_t * LU_pivots_ptr, half *pivots_ptr, half *p_eye,
                                            uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                            const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                            const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int64_t, int64_t>(int64_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
                                               int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int64_t, int32_t>(int32_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
                                               int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int64_t, int16_t>(int16_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
                                               int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int64_t, int8_t>(int8_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
                                              int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int64_t, uint8_t>(uint8_t * LU_pivots_ptr, int64_t *pivots_ptr, int64_t *p_eye,
                                               uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int32_t, int64_t>(int64_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
                                               int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int32_t, int32_t>(int32_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
                                               int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int32_t, int16_t>(int16_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
                                               int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int32_t, int8_t>(int8_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
                                              int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int32_t, uint8_t>(uint8_t * LU_pivots_ptr, int32_t *pivots_ptr, int32_t *p_eye,
                                               uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int16_t, int64_t>(int64_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
                                               int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int16_t, int32_t>(int32_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
                                               int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int16_t, int16_t>(int16_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
                                               int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int16_t, int8_t>(int8_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
                                              int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int16_t, uint8_t>(uint8_t * LU_pivots_ptr, int16_t *pivots_ptr, int16_t *p_eye,
                                               uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                               const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                               const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int8_t, int64_t>(int64_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
                                              int64_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int8_t, int32_t>(int32_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
                                              int32_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int8_t, int16_t>(int16_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
                                              int16_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int8_t, int8_t>(int8_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
                                             int8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                             const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                             const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void TransposeEyeMatrix<int8_t, uint8_t>(uint8_t * LU_pivots_ptr, int8_t *pivots_ptr, int8_t *p_eye,
                                              uint8_t *final_order, const size_t LU_data_size, const int64_t batch_num,
                                              const int64_t LU_pivots_stride, const int64_t LU_data_dim1,
                                              const int64_t LU_pivots_dim, const int64_t pivots_stride,
                                              const uint32_t &device_id, cudaStream_t cuda_stream);




template
CUDA_LIB_EXPORT void CalTrilAux<uint8_t>(const size_t size, const uint8_t *input, const int64_t out_row, const int64_t out_col,
                                         const int64_t LU_row, const int64_t LU_col, uint8_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<uint16_t>(const size_t size, const uint16_t *input, const int64_t out_row, const int64_t out_col,
                                          const int64_t LU_row, const int64_t LU_col, uint16_t *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<uint32_t>(const size_t size, const uint32_t *input, const int64_t out_row, const int64_t out_col,
                                          const int64_t LU_row, const int64_t LU_col, uint32_t *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<uint64_t>(const size_t size, const uint64_t *input, const int64_t out_row, const int64_t out_col,
                                          const int64_t LU_row, const int64_t LU_col, uint64_t *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<int8_t>(const size_t size, const int8_t *input, const int64_t out_row, const int64_t out_col,
                                        const int64_t LU_row, const int64_t LU_col, int8_t *output,
                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<int16_t>(const size_t size, const int16_t *input, const int64_t out_row, const int64_t out_col,
                                         const int64_t LU_row, const int64_t LU_col, int16_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<int>(const size_t size, const int *input, const int64_t out_row, const int64_t out_col,
                                     const int64_t LU_row, const int64_t LU_col, int *output,
                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<int64_t>(const size_t size, const int64_t *input, const int64_t out_row, const int64_t out_col,
                                         const int64_t LU_row, const int64_t LU_col, int64_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<half>(const size_t size, const half *input, const int64_t out_row, const int64_t out_col,
                                      const int64_t LU_row, const int64_t LU_col, half *output,
                                      const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<float>(const size_t size, const float *input, const int64_t out_row, const int64_t out_col,
                                       const int64_t LU_row, const int64_t LU_col, float *output,
                                       const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<double>(const size_t size, const double *input, const int64_t out_row, const int64_t out_col,
                                        const int64_t LU_row, const int64_t LU_col, double *output,
                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTrilAux<bool>(const size_t size, const bool *input, const int64_t out_row, const int64_t out_col,
                                      const int64_t LU_row, const int64_t LU_col, bool *output,
                                      const uint32_t &device_id, cudaStream_t cuda_stream);



template
CUDA_LIB_EXPORT void CalTriuAux<uint8_t>(const size_t size, const uint8_t *input, const int64_t out_row, const int64_t out_col,
                                         const int64_t LU_row, const int64_t LU_col, uint8_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<uint16_t>(const size_t size, const uint16_t *input, const int64_t out_row, const int64_t out_col,
                                          const int64_t LU_row, const int64_t LU_col, uint16_t *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<uint32_t>(const size_t size, const uint32_t *input, const int64_t out_row, const int64_t out_col,
                                          const int64_t LU_row, const int64_t LU_col, uint32_t *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<uint64_t>(const size_t size, const uint64_t *input, const int64_t out_row, const int64_t out_col,
                                          const int64_t LU_row, const int64_t LU_col, uint64_t *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<int8_t>(const size_t size, const int8_t *input, const int64_t out_row, const int64_t out_col,
                                        const int64_t LU_row, const int64_t LU_col, int8_t *output,
                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<int16_t>(const size_t size, const int16_t *input, const int64_t out_row, const int64_t out_col,
                                         const int64_t LU_row, const int64_t LU_col, int16_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<int>(const size_t size, const int *input, const int64_t out_row, const int64_t out_col,
                                     const int64_t LU_row, const int64_t LU_col, int *output,
                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<int64_t>(const size_t size, const int64_t *input, const int64_t out_row, const int64_t out_col,
                                         const int64_t LU_row, const int64_t LU_col, int64_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<half>(const size_t size, const half *input, const int64_t out_row, const int64_t out_col,
                                      const int64_t LU_row, const int64_t LU_col, half *output,
                                      const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<float>(const size_t size, const float *input, const int64_t out_row, const int64_t out_col,
                                       const int64_t LU_row, const int64_t LU_col, float *output,
                                       const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<double>(const size_t size, const double *input, const int64_t out_row, const int64_t out_col,
                                        const int64_t LU_row, const int64_t LU_col, double *output,
                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalTriuAux<bool>(const size_t size, const bool *input, const int64_t out_row, const int64_t out_col,
                                      const int64_t LU_row, const int64_t LU_col, bool *output,
                                      const uint32_t &device_id, cudaStream_t cuda_stream);
