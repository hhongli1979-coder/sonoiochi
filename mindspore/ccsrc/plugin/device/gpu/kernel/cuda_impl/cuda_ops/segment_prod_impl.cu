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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/segment_prod_impl.cuh"
#include <algorithm>

#define UP_DIV(x,y) (((x) + (y) - (1)) / (y))

template <typename DataType>
__device__ DataType ReduceBlock(const DataType &value) {
    extern __shared__ __align__(16) char shared_memory[];
    DataType *shared_memory_ptr = reinterpret_cast<DataType *>(shared_memory);  // [blockDim.y, blockDim.x]
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    DataType reduced = value;
    // Reduce over the y dimension of the block.
    __syncthreads();
    for (unsigned k = blockDim.y / 2; k > 0; k /= 2) {
        if (y < k) {
            reduced *= shared_memory_ptr[(y + k) * blockDim.x + x];  // oprator??
        }
        __syncthreads();
    }
    return reduced;
}


template <typename DataType, typename IndexType>
__global__ void SegmentProdKernel(const DataType *input, const IndexType *segment_ids, DataType *output,
                                  const int init_value, const int empty_segment_value,
                                  size_t outer_size, size_t inner_size, size_t segment_size) {
    const int num_blocks = (inner_size - 1) / blockDim.x + 1;
    // Grid-stride loop over inner dimension blocks.
    for (size_t blk = blockIdx.x; blk < num_blocks; blk += gridDim.x) {
        size_t x = threadIdx.x + blk * blockDim.x;
        size_t y = threadIdx.y;
        bool x_valid = x < inner_size;
        // Grid-stride loop over segment blocks, each processing one segment.
        for (size_t seg = blockIdx.y; seg < segment_size; seg += gridDim.y) {
            // Load segment range.
            size_t begin = segment_ids[seg];
            size_t end = segment_ids[seg + 1];
            // Reduce over the segment.
            DataType result = DataType(init_value);
            // Loop over the segment, reducing blockDim.y elements at a time.
            for (size_t pos = begin; pos < end; pos += blockDim.y) {
                size_t pos_id = pos + y;
                bool y_valid = pos_id < end;
                const int64_t input_idx = static_cast<int64_t>(pos_id) * inner_size + x;
                // Load the input row from global mem.
                DataType block_result = x_valid && y_valid ? input[input_idx] : DataType(init_value);
                // Reduce along the columns of the block, returning result in first row.
                block_result = ReduceBlock(block_result);
                if (y == 0 && x_valid) {
                    result *= block_result;
                }
            }
            if (y == 0 && x_valid) {
                output[seg * inner_size + x] = begin == end ? DataType(empty_segment_value) : result;
            }
        }
    }
    return;
}

// // Return floor(log2(n)) for positive integer n. Returns -1 iff n == 0.
// inline int Log2Floor(uint32_t n) {
//     if (n == 0) return -1;
//     int log = 0;
//     for (int i = 4; i >= 0; --i) {
//         int shift = (1 << i);
//         uint32_t x = n >> shift;
//         if (x) {
//             n = x;
//             log += shift;
//         }
//     }
//     return log;
// }

// // Return floor(log2(n)) for positive integer n. Returns -1 iff n == 0.
// // Log2Floor64() is defined in terms of Log2Floor32()
// inline int Log2Floor64(uint64_t n) {
//     // Scan n first high 32 then low 32 bits.
//     const uint32_t topbits = static_cast<uint32_t>(n >> 32);
//     if (topbits == 0) {
//         // Top bits are zero, so scan in bottom bits
//         return Log2Floor(static_cast<uint32_t>(n));
//     } else {
//         return 32 + Log2Floor(topbits);
//     }
// }

// inline int Log2Ceiling64(uint64_t n) {
//     int floor = Log2Floor64(n);
//     if (n == (n & ~(n - 1))) {  // zero or a power of two
//         return floor;
//     } else {
//         return floor + 1;
//     }
// }

template <typename DataType, typename IndexType>
CUDA_LIB_EXPORT void SegmentProd(const DataType *input, const IndexType *segment_ids, DataType *output, 
                                 size_t outer_size, size_t inner_size, size_t segment_size, 
                                 const uint32_t &device_id, cudaStream_t cuda_stream) {
    // 实现GPU上运行的核函数
    const int init_value = 1;
    const int empty_segment_value = 1;
    // const unsigned int max_grid_x = (1u << 31) - 1;
    // const unsigned int max_grid_y = (1u << 16) - 1;
    // const unsigned int max_block_size = 1024;  // Can be tuned for perf (<= 1024)
    // const unsigned int min_block_size = 64;  // Can be tuned for perf
    // unsigned int inner_pow2 = 1u << Log2Ceiling64(inner_size);
    // // This is a heuristic that first allocates threads in the block to the inner
    // // (x) dimension (which is most efficient) and then allocates the rest to the
    // // reduction (y) dimension (which is less efficient but increases
    // // parallelism).
    // unsigned int block_x = std::min(inner_pow2, static_cast<unsigned int>(max_block_size));
    // const unsigned int avg_reduce_size = UP_DIV(outer_size, segment_size);
    // const unsigned int avg_reduce_size_pow2 = 1u << Log2Ceiling64(avg_reduce_size);
    // dim3 block(block_x, std::min(avg_reduce_size_pow2, UP_DIV(block_x, min_block_size)));
    // dim3 grid(std::min(static_cast<unsigned int>(UP_DIV(inner_size, block.x)), max_grid_x), // block_x or block.x??
    //           std::min(static_cast<unsigned int>(segment_size), max_grid_y));
    // unsigned int share_memory_bytes = block.x * block.y * sizeof(DataType);
    SegmentProdKernel<<<CUDA_BLOCKS(device_id, outer_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
        input, segment_ids, output, init_value, empty_segment_value, outer_size, inner_size, segment_size);

}

// 一些函数模板实例化
template CUDA_LIB_EXPORT void SegmentProd<float, int32_t>(const float *input, const int32_t *segment_ids, 
                                                          float *output, size_t outer_size, size_t inner_size, 
                                                          size_t segment_size, 
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<double, int32_t>(const double *input, const int32_t *segment_ids, 
                                                           double *output, size_t outer_size, size_t inner_size, 
                                                           size_t segment_size, 
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<half, int32_t>(const half *input, const int32_t *segment_ids, 
                                                         half *output, size_t outer_size, size_t inner_size, 
                                                         size_t segment_size, 
                                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<int8_t, int32_t>(const int8_t *input, const int32_t *segment_ids, 
                                                           int8_t *output, size_t outer_size, size_t inner_size, 
                                                           size_t segment_size, 
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<int16_t, int32_t>(const int16_t *input, const int32_t *segment_ids, 
                                                            int16_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream); 
template CUDA_LIB_EXPORT void SegmentProd<int32_t, int32_t>(const int32_t *input, const int32_t *segment_ids, 
                                                            int32_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);   
template CUDA_LIB_EXPORT void SegmentProd<int64_t, int32_t>(const int64_t *input, const int32_t *segment_ids, 
                                                            int64_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<uint8_t, int32_t>(const uint8_t *input, const int32_t *segment_ids, 
                                                            uint8_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<uint16_t, int32_t>(const uint16_t *input, const int32_t *segment_ids, 
                                                             uint16_t *output, size_t outer_size, size_t inner_size, 
                                                             size_t segment_size, 
                                                             const uint32_t &device_id, cudaStream_t cuda_stream); 
template CUDA_LIB_EXPORT void SegmentProd<uint32_t, int32_t>(const uint32_t *input, const int32_t *segment_ids, 
                                                             uint32_t *output, size_t outer_size, size_t inner_size, 
                                                             size_t segment_size, 
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);   
template CUDA_LIB_EXPORT void SegmentProd<uint64_t, int32_t>(const uint64_t *input, const int32_t *segment_ids, 
                                                             uint64_t *output, size_t outer_size, size_t inner_size, 
                                                             size_t segment_size, 
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<float, int64_t>(const float *input, const int64_t *segment_ids, 
                                                          float *output, size_t outer_size, size_t inner_size, 
                                                          size_t segment_size, 
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<double, int64_t>(const double *input, const int64_t *segment_ids, 
                                                           double *output, size_t outer_size, size_t inner_size, 
                                                           size_t segment_size, 
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<half, int64_t>(const half *input, const int64_t *segment_ids, 
                                                         half *output, size_t outer_size, size_t inner_size, 
                                                         size_t segment_size, 
                                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<int8_t, int64_t>(const int8_t *input, const int64_t *segment_ids, 
                                                           int8_t *output, size_t outer_size, size_t inner_size, 
                                                           size_t segment_size, 
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<int16_t, int64_t>(const int16_t *input, const int64_t *segment_ids, 
                                                            int16_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream); 
template CUDA_LIB_EXPORT void SegmentProd<int32_t, int64_t>(const int32_t *input, const int64_t *segment_ids, 
                                                            int32_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);   
template CUDA_LIB_EXPORT void SegmentProd<int64_t, int64_t>(const int64_t *input, const int64_t *segment_ids, 
                                                            int64_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<uint8_t, int64_t>(const uint8_t *input, const int64_t *segment_ids, 
                                                            uint8_t *output, size_t outer_size, size_t inner_size, 
                                                            size_t segment_size, 
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SegmentProd<uint16_t, int64_t>(const uint16_t *input, const int64_t *segment_ids, 
                                                             uint16_t *output, size_t outer_size, size_t inner_size, 
                                                             size_t segment_size, 
                                                             const uint32_t &device_id, cudaStream_t cuda_stream); 
template CUDA_LIB_EXPORT void SegmentProd<uint32_t, int64_t>(const uint32_t *input, const int64_t *segment_ids, 
                                                             uint32_t *output, size_t outer_size, size_t inner_size, 
                                                             size_t segment_size, 
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);   
template CUDA_LIB_EXPORT void SegmentProd<uint64_t, int64_t>(const uint64_t *input, const int64_t *segment_ids, 
                                                             uint64_t *output, size_t outer_size, size_t inner_size, 
                                                             size_t segment_size, 
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);