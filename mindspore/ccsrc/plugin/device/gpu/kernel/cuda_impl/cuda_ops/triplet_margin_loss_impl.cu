/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "triplet_margin_loss_impl.cuh"

__device__ __forceinline__ int64_t Index(const int64_t &index, const int64_t &dim) { return dim == 1 ? 0 : index; }

__device__ int64_t TransBroadcastPos(const int64_t size, const size_t shape_size, const int64_t *src_shape,
                                     const int64_t *dst_shape, size_t dst_pos)
{
    int64_t dst_index_array[8];
    int64_t tmp_pos = dst_pos;

    int64_t pos_size = size / dst_shape[0];
    dst_index_array[0] = tmp_pos / pos_size;
    for (size_t i = 1; i < shape_size; i++)
    {
        tmp_pos -= dst_index_array[i - 1] * pos_size;
        pos_size = pos_size / dst_shape[i];
        dst_index_array[i] = tmp_pos / pos_size;
    }
    int64_t src_pos = 0;
    int64_t src_size = 1;
    for (size_t i = 0; i < shape_size; i++)
    {
        src_size *= src_shape[i];
    }
    for (size_t i = 0; i < shape_size; i++)
    {
        src_size /= src_shape[i];
        size_t length_by_index = Index(dst_index_array[i], src_shape[i]) * src_size;
        src_pos += length_by_index;
    }
    return src_pos;
}

template <typename T, typename S>
__global__ void PairwiseDistanceWithBroadcast(const int64_t size, const size_t shape_size,
                                              const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                              const T *anchor, const T *positive, const T *negative,
                                              const size_t bound, const size_t outer_size, const size_t inner_size,
                                              S *tem_output, const size_t n, const int64_t p, const float eps)
{

    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n * outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        size_t mode = pos / (outer_size * inner_size);
        size_t idx = pos % (outer_size * inner_size);
        size_t input_offset;
        int64_t anchor_offset, positive_offset, negative_offset;
        S res = 0;
        if (mode == 0)
        { // dis_pos
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                anchor_offset = TransBroadcastPos(size, shape_size, anchor_shape, dst_shape, input_offset);
                positive_offset = TransBroadcastPos(size, shape_size, positive_shape, dst_shape, input_offset);
                S base = abs(static_cast<T>(anchor[anchor_offset] - positive[positive_offset]) + static_cast<S>(eps));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else if (mode == 1)
        {                                             // dis_neg
            size_t x = idx / inner_size % outer_size; //
            size_t y = idx % inner_size;              //
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                anchor_offset = TransBroadcastPos(size, shape_size, anchor_shape, dst_shape, input_offset);
                negative_offset = TransBroadcastPos(size, shape_size, negative_shape, dst_shape, input_offset);
                S base = abs(static_cast<T>(anchor[anchor_offset] - negative[negative_offset]) + static_cast<S>(eps));

                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else
        {                                             // dis_swap
            size_t x = idx / inner_size % outer_size; //
            size_t y = idx % inner_size;              //
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                positive_offset = TransBroadcastPos(size, shape_size, positive_shape, dst_shape, input_offset);
                negative_offset = TransBroadcastPos(size, shape_size, negative_shape, dst_shape, input_offset);
                S base = abs(static_cast<T>(positive[positive_offset] - negative[negative_offset]) + static_cast<S>(eps));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        res = pow(res, static_cast<S>(1.0 / p));
        tem_output[pos] = res;
    }
    return;
}

template <typename T, typename S>
__global__ void PairwiseDistanceWithoutBroadcast(const T *anchor, const T *positive, const T *negative,
                                                 const size_t bound, const size_t outer_size, const size_t inner_size,
                                                 S *tem_output, const size_t n, const int64_t p, const float eps)
{

    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n * outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        size_t mode = pos / (outer_size * inner_size);
        size_t idx = pos % (outer_size * inner_size);
        size_t input_offset;
        S res = 0;
        if (mode == 0)
        { // dis_pos
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y; //
                S base = abs(static_cast<T>(anchor[input_offset] - positive[input_offset]) + static_cast<S>(eps));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else if (mode == 1)
        {                                             // dis_neg
            size_t x = idx / inner_size % outer_size; //
            size_t y = idx % inner_size;              //
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y; // inner_size
                S base = abs(static_cast<T>(anchor[input_offset] - negative[input_offset]) + static_cast<S>(eps));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else
        {                                             // dis_swap
            size_t x = idx / inner_size % outer_size; //
            size_t y = idx % inner_size;              //
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                S base = abs(static_cast<T>(positive[input_offset] - negative[input_offset]) + static_cast<S>(eps));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        res = pow(res, static_cast<S>(1.0 / p));
        tem_output[pos] = res;
    }
    return;
}

template <typename M, typename S>
__global__ void MaxSwapFalse(S *tem_output, const size_t outer_size, const size_t inner_size, const M *margin)
{
    S lower_bound = 0;
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        tem_output[pos] = max(static_cast<S>(margin[0]) + tem_output[pos] - tem_output[pos + outer_size * inner_size], lower_bound);
    }
    return;
}

template <typename M, typename S>
__global__ void MaxSwapTrue(S *tem_output, const size_t outer_size, const size_t inner_size, const M *margin)
{
    S lower_bound = 0;
    size_t ktwo = 2;
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        S dist_neg = min(tem_output[pos + outer_size * inner_size], tem_output[pos + ktwo * outer_size * inner_size]);
        tem_output[pos] = max(static_cast<S>(margin[0]) + tem_output[pos] - dist_neg, lower_bound);
    }
    return;
}

template <typename S>
__global__ void ReductionNone(S *tem_output, const size_t out_size, S *output)
{
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += gridDim.x * blockDim.x)
    {
        output[pos] = tem_output[pos];
    }
    return;
}

template <typename S>
__global__ void AddTile(S *tmp_loss, size_t index)
{
    tmp_loss[0] += tmp_loss[index];
}

template <typename S>
__global__ void PartialSum(S *tmp_loss, size_t stride)
{
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += blockDim.x * gridDim.x)
    {
        tmp_loss[i] += tmp_loss[i + stride];
    }
}

template <typename S>
__global__ void ReductionNotNone(S *tem_output, S *output, const int k)
{
    output[0] = tem_output[0] / k;
}

// half
template <>
__global__ void PairwiseDistanceWithoutBroadcast(const half *anchor, const half *positive, const half *negative,
                                                 const size_t bound, const size_t outer_size, const size_t inner_size,
                                                 half *tem_output, const size_t n, const int64_t p, const float eps)
{

    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n * outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        size_t mode = pos / (outer_size * inner_size);
        size_t idx = pos % (outer_size * inner_size);
        size_t input_offset;
        __half res = 0;
        if (mode == 0)
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                __half base = __habs(__hadd(__hsub(anchor[input_offset], positive[input_offset]), __float2half(eps)));
                __half tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = __hmul(tem, base);
                }
                res += tem;
            }
        }
        else if (mode == 1)
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                __half base = __habs(__hadd(__hsub(anchor[input_offset], negative[input_offset]), __float2half(eps)));
                __half tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = __hmul(tem, base);
                }
                res += tem;
            }
        }
        else
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                __half base = __habs(__hadd(__hsub(positive[input_offset], negative[input_offset]), __float2half(eps)));
                __half tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = __hmul(tem, base);
                }
                res += tem;
            }
        }
        res = __float2half(pow(__half2float(res), static_cast<float>(1.0 / p)));
        tem_output[pos] = res;
    }
    return;
}

template <>
__global__ void PairwiseDistanceWithBroadcast(const int64_t size, const size_t shape_size,
                                              const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                              const half *anchor, const half *positive, const half *negative,
                                              const size_t bound, const size_t outer_size, const size_t inner_size,
                                              half *tem_output, const size_t n, const int64_t p, const float eps)
{

    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n * outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        size_t mode = pos / (outer_size * inner_size);
        size_t idx = pos % (outer_size * inner_size);
        size_t input_offset;
        int64_t anchor_offset, positive_offset, negative_offset;
        half res = 0;
        if (mode == 0)
        { // dis_pos
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                anchor_offset = TransBroadcastPos(size, shape_size, anchor_shape, dst_shape, input_offset);
                positive_offset = TransBroadcastPos(size, shape_size, positive_shape, dst_shape, input_offset);
                __half base = __habs(__hadd(__hsub(anchor[anchor_offset], positive[positive_offset]), __float2half(eps)));
                __half tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = __hmul(tem, base);
                }
                res += tem;
            }
        }
        else if (mode == 1)
        { // dis_neg
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                anchor_offset = TransBroadcastPos(size, shape_size, anchor_shape, dst_shape, input_offset);
                negative_offset = TransBroadcastPos(size, shape_size, negative_shape, dst_shape, input_offset);
                __half base = __habs(__hadd(__hsub(anchor[anchor_offset], negative[negative_offset]), __float2half(eps)));
                __half tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = __hmul(tem, base);
                }
                res += tem;
            }
        }
        else
        { // dis_swap
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                positive_offset = TransBroadcastPos(size, shape_size, positive_shape, dst_shape, input_offset);
                negative_offset = TransBroadcastPos(size, shape_size, negative_shape, dst_shape, input_offset);
                __half base = __habs(__hadd(__hsub(positive[positive_offset], negative[negative_offset]), __float2half(eps)));
                __half tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = __hmul(tem, base);
                }
                res += tem;
            }
        }
        res = __float2half(pow(__half2float(res), static_cast<float>(1.0 / p)));
        tem_output[pos] = res;
    }
    return;
}

// half
template <typename M>
__global__ void MaxSwapFalse(half *tem_output, const size_t outer_size, const size_t inner_size, const M *margin)
{
    float lower_bound = 0;
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        float margin_real = static_cast<float>(margin[0]);
        tem_output[pos] = __float2half(max(__half2float(__hadd(__float2half(margin_real), __hsub(tem_output[pos], tem_output[pos + outer_size * inner_size]))), lower_bound));
    }
    return;
}

// half
template <typename M>
__global__ void MaxSwapTrue(half *tem_output, const size_t outer_size, const size_t inner_size, const M *margin)
{
    float lower_bound = 0;
    size_t ktwo = 2;
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        half dist_neg = __float2half(min(__half2float(tem_output[pos + outer_size * inner_size]), __half2float(tem_output[pos + ktwo * outer_size * inner_size]))); // min
        float margin_real = static_cast<float>(margin[0]);
        tem_output[pos] = __float2half(max(__half2float(__hadd(__float2half(margin_real), __hsub(tem_output[pos], dist_neg))), lower_bound)); //+
    }
    return;
}
// half
template <>
__global__ void ReductionNotNone(half *tem_output, half *output, const int k)
{
    output[0] = __hdiv(tem_output[0], k);
}

// Complex
template <typename S>
__global__ void PairwiseDistanceWithoutBroadcast(const Complex<S> *anchor, const Complex<S> *positive, const Complex<S> *negative,
                                                 const size_t bound, const size_t outer_size, const size_t inner_size,
                                                 S *tem_output, const size_t n, const int64_t p, const float eps)
{

    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n * outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        size_t mode = pos / (outer_size * inner_size);
        size_t idx = pos % (outer_size * inner_size);
        size_t input_offset;
        S res = 0;
        if (mode == 0)
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                Complex<S> base_complex = anchor[input_offset] - positive[input_offset] + static_cast<S>(eps);
                S base = sqrt((base_complex.real() * base_complex.real() + base_complex.imag() * base_complex.imag()));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else if (mode == 1)
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                Complex<S> base_complex = anchor[input_offset] - negative[input_offset] + static_cast<S>(eps);
                S base = sqrt((base_complex.real() * base_complex.real() + base_complex.imag() * base_complex.imag()));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                Complex<S> base_complex = positive[input_offset] - negative[input_offset] + static_cast<S>(eps);
                S base = sqrt((base_complex.real() * base_complex.real() + base_complex.imag() * base_complex.imag()));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        res = pow(res, static_cast<S>(1.0 / p));
        tem_output[pos] = res;
    }
    return;
}

// Complex
template <typename S>
__global__ void PairwiseDistanceWithBroadcast(const int64_t size, const size_t shape_size,
                                              const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                              const Complex<S> *anchor, const Complex<S> *positive, const Complex<S> *negative,
                                              const size_t bound, const size_t outer_size, const size_t inner_size,
                                              S *tem_output, const size_t n, const int64_t p, const float eps)
{

    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n * outer_size * inner_size;
         pos += gridDim.x * blockDim.x)
    {
        size_t mode = pos / (outer_size * inner_size);
        size_t idx = pos % (outer_size * inner_size);
        size_t input_offset;
        int64_t anchor_offset, positive_offset, negative_offset;
        S res = 0;
        if (mode == 0)
        { // dis_pos
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                anchor_offset = TransBroadcastPos(size, shape_size, anchor_shape, dst_shape, input_offset);
                positive_offset = TransBroadcastPos(size, shape_size, positive_shape, dst_shape, input_offset);
                Complex<S> base_complex = anchor[anchor_offset] - positive[positive_offset] + static_cast<S>(eps);
                S base = sqrt((base_complex.real() * base_complex.real() + base_complex.imag() * base_complex.imag()));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else if (mode == 1)
        {
            size_t x = idx / inner_size % outer_size; //
            size_t y = idx % inner_size;              //
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                anchor_offset = TransBroadcastPos(size, shape_size, anchor_shape, dst_shape, input_offset);
                negative_offset = TransBroadcastPos(size, shape_size, negative_shape, dst_shape, input_offset);
                Complex<S> base_complex = anchor[anchor_offset] - negative[negative_offset] + static_cast<S>(eps);
                S base = sqrt((base_complex.real() * base_complex.real() + base_complex.imag() * base_complex.imag()));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        else
        {
            size_t x = idx / inner_size % outer_size;
            size_t y = idx % inner_size;
            for (int i = 0; i < bound; i++)
            {
                input_offset = x * bound * inner_size + i * inner_size + y;
                positive_offset = TransBroadcastPos(size, shape_size, positive_shape, dst_shape, input_offset);
                negative_offset = TransBroadcastPos(size, shape_size, negative_shape, dst_shape, input_offset);
                Complex<S> base_complex = positive[positive_offset] - negative[negative_offset] + static_cast<S>(eps);
                S base = sqrt((base_complex.real() * base_complex.real() + base_complex.imag() * base_complex.imag()));
                S tem = base;
                for (int64_t i = 1; i < p; i++)
                {
                    tem = tem * base;
                }
                res += tem;
            }
        }
        res = pow(res, static_cast<S>(1.0 / p));
        tem_output[pos] = res;
    }
    return;
}

template <typename T, typename M, typename S>
void CalTripletMarginLoss(const T *anchor, const T *positive, const T *negative,
                          S *output, S *tem_output,
                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                          const M *margin, const int64_t p, const float eps,
                          const std::string reduction, const bool swap, const bool need_broadcast,
                          const uint32_t &device_id, cudaStream_t cuda_stream)
{
    const int64_t size = outer_size * inner_size * bound;

    if (need_broadcast)
    {
        if (swap)
        {
            const size_t n = 3;
            PairwiseDistanceWithBroadcast<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                size, shape_size,
                anchor_shape, positive_shape, negative_shape, dst_shape,
                anchor, positive, negative,
                bound, outer_size, inner_size, tem_output,
                n, p, eps);
            MaxSwapTrue<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                tem_output, outer_size, inner_size, margin);
        }
        else
        {
            const size_t n = 2;
            PairwiseDistanceWithBroadcast<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                size, shape_size,
                anchor_shape, positive_shape, negative_shape, dst_shape,
                anchor, positive, negative,
                bound, outer_size, inner_size, tem_output,
                n, p, eps);
            MaxSwapFalse<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                tem_output, outer_size, inner_size, margin);
        }
    }
    else
    {
        if (swap)
        {
            const size_t n = 3;
            PairwiseDistanceWithoutBroadcast<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                anchor, positive, negative,
                bound, outer_size, inner_size, tem_output,
                n, p, eps);
            MaxSwapTrue<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                tem_output, outer_size, inner_size, margin);
        }
        else
        {
            const size_t n = 2;
            PairwiseDistanceWithoutBroadcast<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                anchor, positive, negative,
                bound, outer_size, inner_size, tem_output,
                n, p, eps);
            MaxSwapFalse<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
                tem_output, outer_size, inner_size, margin);
        }
    }
    const size_t out_size = outer_size * inner_size;
    if (reduction == "none")
    {
        ReductionNone<<<CUDA_BLOCKS(device_id, inner_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(tem_output, out_size, output);
    }
    else if (reduction == "sum" || reduction == "mean")
    {
        const int kone = 1;
        if (out_size % 2 == 1 && out_size != 1)
        {
            AddTile<<<1, 1, 0, cuda_stream>>>(tem_output, out_size - 1);
        }
        for (size_t stride = out_size / 2; stride > 0; stride >>= 1)
        {
            PartialSum<<<CUDA_BLOCKS(device_id, stride), CUDA_THREADS(device_id), 0, cuda_stream>>>(tem_output, stride);
            if (stride > 2 && stride % 2 == 1)
            {
                AddTile<<<1, 1, 0, cuda_stream>>>(tem_output, stride - 1);
            }
        }
        if (reduction == "sum")
        {
            ReductionNotNone<<<1, 1, 0, cuda_stream>>>(tem_output, output, kone);
        }
        else if (reduction == "mean")
        {
            ReductionNotNone<<<1, 1, 0, cuda_stream>>>(tem_output, output, out_size);
        }
    }
    return;
}

template CUDA_LIB_EXPORT void CalTripletMarginLoss<int8_t, float, float>(const int8_t *anchor, const int8_t *positive, const int8_t *negative,
                                                                         float *output, float *tem_output,
                                                                         const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                         const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                         const float *margin, const int64_t p, const float eps,
                                                                         const std::string reduction, const bool swap, const bool need_broadcast,
                                                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<int16_t, float, float>(const int16_t *anchor, const int16_t *positive, const int16_t *negative,
                                                                          float *output, float *tem_output,
                                                                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                          const float *margin, const int64_t p, const float eps,
                                                                          const std::string reduction, const bool swap, const bool need_broadcast,
                                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<int32_t, float, float>(const int32_t *anchor, const int32_t *positive, const int32_t *negative,
                                                                          float *output, float *tem_output,
                                                                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                          const float *margin, const int64_t p, const float eps,
                                                                          const std::string reduction, const bool swap, const bool need_broadcast,
                                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<int64_t, float, float>(const int64_t *anchor, const int64_t *positive, const int64_t *negative,
                                                                          float *output, float *tem_output,
                                                                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                          const float *margin, const int64_t p, const float eps,
                                                                          const std::string reduction, const bool swap, const bool need_broadcast,
                                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint8_t, float, float>(const uint8_t *anchor, const uint8_t *positive, const uint8_t *negative,
                                                                          float *output, float *tem_output,
                                                                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                          const float *margin, const int64_t p, const float eps,
                                                                          const std::string reduction, const bool swap, const bool need_broadcast,
                                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint16_t, float, float>(const uint16_t *anchor, const uint16_t *positive, const uint16_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const float *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint32_t, float, float>(const uint32_t *anchor, const uint32_t *positive, const uint32_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const float *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint64_t, float, float>(const uint64_t *anchor, const uint64_t *positive, const uint64_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const float *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<double, float, double>(const double *anchor, const double *positive, const double *negative,
                                                                          double *output, double *tem_output,
                                                                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                          const float *margin, const int64_t p, const float eps,
                                                                          const std::string reduction, const bool swap, const bool need_broadcast,
                                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<float, float, float>(const float *anchor, const float *positive, const float *negative,
                                                                        float *output, float *tem_output,
                                                                        const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                        const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                        const float *margin, const int64_t p, const float eps,
                                                                        const std::string reduction, const bool swap, const bool need_broadcast,
                                                                        const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<half, float, half>(const half *anchor, const half *positive, const half *negative,
                                                                      half *output, half *tem_output,
                                                                      const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                      const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                      const float *margin, const int64_t p, const float eps,
                                                                      const std::string reduction, const bool swap, const bool need_broadcast,
                                                                      const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<Complex<float>, float, float>(const Complex<float> *anchor, const Complex<float> *positive, const Complex<float> *negative,
                                                                                 float *output, float *tem_output,
                                                                                 const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                                 const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                                 const float *margin, const int64_t p, const float eps,
                                                                                 const std::string reduction, const bool swap, const bool need_broadcast,
                                                                                 const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<Complex<double>, float, double>(const Complex<double> *anchor, const Complex<double> *positive, const Complex<double> *negative,
                                                                                   double *output, double *tem_output,
                                                                                   const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                                   const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                                   const float *margin, const int64_t p, const float eps,
                                                                                   const std::string reduction, const bool swap, const bool need_broadcast,
                                                                                   const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<int8_t, double, float>(const int8_t *anchor, const int8_t *positive, const int8_t *negative,
                                                                          float *output, float *tem_output,
                                                                          const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                          const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                          const double *margin, const int64_t p, const float eps,
                                                                          const std::string reduction, const bool swap, const bool need_broadcast,
                                                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<int16_t, double, float>(const int16_t *anchor, const int16_t *positive, const int16_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const double *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<int32_t, double, float>(const int32_t *anchor, const int32_t *positive, const int32_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const double *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<int64_t, double, float>(const int64_t *anchor, const int64_t *positive, const int64_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const double *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint8_t, double, float>(const uint8_t *anchor, const uint8_t *positive, const uint8_t *negative,
                                                                           float *output, float *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const double *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint16_t, double, float>(const uint16_t *anchor, const uint16_t *positive, const uint16_t *negative,
                                                                            float *output, float *tem_output,
                                                                            const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                            const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                            const double *margin, const int64_t p, const float eps,
                                                                            const std::string reduction, const bool swap, const bool need_broadcast,
                                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint32_t, double, float>(const uint32_t *anchor, const uint32_t *positive, const uint32_t *negative,
                                                                            float *output, float *tem_output,
                                                                            const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                            const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                            const double *margin, const int64_t p, const float eps,
                                                                            const std::string reduction, const bool swap, const bool need_broadcast,
                                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<uint64_t, double, float>(const uint64_t *anchor, const uint64_t *positive, const uint64_t *negative,
                                                                            float *output, float *tem_output,
                                                                            const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                            const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                            const double *margin, const int64_t p, const float eps,
                                                                            const std::string reduction, const bool swap, const bool need_broadcast,
                                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<double, double, double>(const double *anchor, const double *positive, const double *negative,
                                                                           double *output, double *tem_output,
                                                                           const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                           const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                           const double *margin, const int64_t p, const float eps,
                                                                           const std::string reduction, const bool swap, const bool need_broadcast,
                                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalTripletMarginLoss<float, double, float>(const float *anchor, const float *positive, const float *negative,
                                                                         float *output, float *tem_output,
                                                                         const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                         const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                         const double *margin, const int64_t p, const float eps,
                                                                         const std::string reduction, const bool swap, const bool need_broadcast,
                                                                         const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<half, double, half>(const half *anchor, const half *positive, const half *negative,
                                                                       half *output, half *tem_output,
                                                                       const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                       const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                       const double *margin, const int64_t p, const float eps,
                                                                       const std::string reduction, const bool swap, const bool need_broadcast,
                                                                       const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<Complex<float>, double, float>(const Complex<float> *anchor, const Complex<float> *positive, const Complex<float> *negative,
                                                                                  float *output, float *tem_output,
                                                                                  const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                                  const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                                  const double *margin, const int64_t p, const float eps,
                                                                                  const std::string reduction, const bool swap, const bool need_broadcast,
                                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalTripletMarginLoss<Complex<double>, double, double>(const Complex<double> *anchor, const Complex<double> *positive, const Complex<double> *negative,
                                                                                    double *output, double *tem_output,
                                                                                    const int64_t *anchor_shape, const int64_t *positive_shape, const int64_t *negative_shape, const int64_t *dst_shape,
                                                                                    const size_t outer_size, const size_t inner_size, const size_t bound, const size_t shape_size,
                                                                                    const double *margin, const int64_t p, const float eps,
                                                                                    const std::string reduction, const bool swap, const bool need_broadcast,
                                                                                    const uint32_t &device_id, cudaStream_t cuda_stream);
