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

#include <stdint.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/rnntloss_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"
template <typename T>
inline __device__ T LogSumExp(T a, T b) {
  if (a == -T(INFINITY)) {
    return b;
  }
  if (b == -T(INFINITY)) {
    return a;
  }
  if (a > b) {
    return log1p(exp(b - a)) + a;
  } else {
    return log1p(exp(a - b)) + b;
  }
}
// parallel in B dim
template <typename T>
__global__ void ComputeAlphaKernel(const T *log_probs, const int32_t *labels, const int32_t *input_lengths,
                                   const int32_t *label_lengths, const int *blank_label, const size_t *input_shape,
                                   const int thread_use_num, const int max_thread_num, T *alphas, T *llForward) {
  int b = threadIdx.x;
  size_t maxB = input_shape[0];
  size_t maxT = input_shape[1];
  size_t maxU = input_shape[2];
  size_t maxV = input_shape[3];
  for (int i = 0; i < thread_use_num; ++i) {
    b = b + i * max_thread_num;
    if (b >= maxB) {
      break;
    }
    const int T = input_lengths[b];
    const int U = label_lengths[b] + 1;
    // labels: [maxB, maxU-1], label([maxU-1]) = labels[b, 0] = labels + b * (maxU - 1)
    const int *label = labels + b * (maxU - 1);
    // alphas: [maxB, maxT, maxU], alpha ([maxT, maxU]) = alphas[b, 0, 0] = alphas + b * maxT * maxU;
    // alpha[t,u] = alpha[t * maxU + u]
    const int *alpha = alphas + b * maxT * maxU;
    alpha[0] = 0;
    // log_probs: [maxB, maxT, maxU, maxV], log_prob ([maxT, maxU, maxV]) = log_probs[b, 0, 0, 0]
    //  = log_probs + b * maxT * maxU * maxV
    // log_prob[t, u, v] = log_prob[t * maxU * maxV + u * maxV + v]
    const int *log_prob = log_probs + b * maxT * maxU * maxV;

    for (int t = 0; t < T; ++t) {
      for (int u = 0; u < U; ++u) {
        if (u == 0 && t > 0) {
          // alpha[t, 0] = alpha[t-1, 0] + log_probs[t-1, 0, blank_label]
          alpha[t * maxU + u] = alpha[(t - 1) * maxU + u] + log_prob[(t - 1) * maxU * maxV + blank_label];
        } else if (t == 0 && u > 0) {
          // alpha[0, u] = alpha[0, u-1] + log_probs[0, u-1, label[u-1]]
          alpha[u] = alpha[u - 1] + log_probs[(u - 1) * maxV + label[u - 1]];
        } else if (t > 0 && u > 0) {
          // no_emit = alphas[t-1,u] + log_probs[t-1, u, blank_label]
          // emit = alpha[t, u-1] + log_probs[t, u-1, label[u-1]]
          // alpha[t, u] = logsumexp(emit, no_emit)
          T no_emit = alpha[(t - 1) * maxU + u] + log_prob[(t - 1) * maxU * maxV + u * maxV + blank_label];
          T emit = alpha[t * maxU + u - 1] + log_probs[t * maxU * maxV + (u - 1) * maxV + label[u - 1]];
          alpha[t * maxU + u] = LogSumExp<T>(emit, no_emit);
        }
      }
    }

    // loglike = alpha[T-1, U-1] + log_probs[T-1, U-1, blank_label]
    T loglike = alpha[(T - 1) * maxU + U - 1] + log_prob[(T - 1) * maxU * maxV + (U - 1) * maxV + blank_label];
    llForward[b] = loglike;
  }
}

// parallel in B, U
template <typename T>
__global__ void ComputeBetaKernel(const T *log_probs, const int32_t *labels, const int32_t *input_lengths,
                                  const int32_t *label_lengths, const int *blank_label, const size_t *input_shape,
                                  const int thread_use_num, const int max_thread_num, T *betas, T *llBackward) {
  int b = threadIdx.x;
  size_t maxB = input_shape[0];
  size_t maxT = input_shape[1];
  size_t maxU = input_shape[2];
  size_t maxV = input_shape[3];
  for (int i = 0; i < thread_use_num; ++i) {
    b = b + i * max_thread_num;
    if (b >= maxB) {
      break;
    }
    const int T = input_lengths[b];
    const int U = label_lengths[b] + 1;
    // labels: [maxB, maxU-1], label([maxU-1]) = labels[b, 0] = labels + b * (maxU - 1)
    const int *label = labels + b * (maxU - 1);
    // betas: [maxB, maxT, maxU], beta ([maxT, maxU]) = betas[b, 0, 0] = betas + b * maxT * maxU;
    // beta[t,u] = beta[t * maxU + u]
    const int *beta = betas + b * maxT * maxU;
    // log_probs: [maxB, maxT, maxU, maxV], log_prob ([maxT, maxU, maxV]) = log_probs[b, 0, 0, 0]
    //  = log_probs + b * maxT * maxU * maxV
    // log_prob[t, u, v] = log_prob[t * maxU * maxV + u * maxV + v]
    const int *log_prob = log_probs + b * maxT * maxU * maxV;

    // beta[T-1, U-1] = log_prob[T-1, U-1, blank_label];
    beta[(T - 1) * maxU + u - 1] = log_prob[(T - 1) * maxU * maxV + (U - 1) * maxV + blank_label];

    for (int t = T - 1; t >= 0; --t) {
      for (int u = U - 1; u >= 0; --u) {
        if (u == U - 1 && t < T - 1) {
          // beta[t, U-1] = beta[t+1, U-1] + log_prob[t, U-1, blank_label];
          beta[t * maxU + U - 1] =
            beta[(t + 1) * maxU + U - 1] + log_prob[t * maxU * maxV + (U - 1) * maxV + blank_label];
        } else if (t == T - 1 && u < U - 1) {
          // beta[T-1, u] = beta[T-1, u+1] + log_prob[T-1, u, label[u]];
          beta[(T - 1) * maxU + u] =
            beta[(T - 1) * maxU + u + 1] + log_probs[(T - 1) * maxU * maxV + u * maxV + label[u]];
        } else if (t < T - 1 && u < U - 1) {
          // no_emit = beta[t+1,u] + log_probs[t, u, blank_label]
          // emit = beta[t, u+1] + log_probs[t, u, label[u]]
          // beta[t, u] = logsumexp(emit, no_emit)
          T no_emit = beta[(t + 1) * maxU + u] + log_prob[t * maxU * maxV + u * maxV + blank_label];
          T emit = beta[t * maxU + u + 1] + log_probs[t * maxU * maxV + u * maxV + label[u]];
          beta[t * maxU + u] = LogSumExp<T>(emit, no_emit);
        }
      }
    }

    llBackward[b] = beta[0];
  }
}

template <typename T>
void RnntLossForward(const T *log_probs, const int32_t *labels, const int32_t *input_lengths,
                     const int32_t *label_lengths, const int *blank_label, const size_t *input_shape, int32_t *costs,
                     T *grads, const size_t num_count, uint32_t device_id, cudaStream_t cuda_stream) {
  size_t B = input_shape[0];
  size_t T = input_shape[1];
  size_t U = input_shape[2];
  /**
  int cuda_block_num = CUDA_BLOCKS(device_id, B);
  int max_thread;
  if (U < T) {
    max_thread = U;
  } else {
    max_thread = T;
  }
  int cuda_thread_num = CUDA_THREADS(device_id, max_thread);
    // if cuda_block_num or cuda_thread_num is less than B/T/U, use it repeatly
    int block_use_num = B / cuda_block_num;
  if (B % cuda_block_num != 0) {
    block_use_num += 1;
  }
  int thread_use_num = max_thread / cuda_thread_num;
  if (max_thread % cuda_thread_num != 0) {
    thread_use_num += 1;
  }*/
  int cuda_thread_num = CUDA_THREADS(device_id, B);
  int thread_use_num = B / cuda_thread_num;
  if (B % cuda_thread_num != 0) {
    thread_use_num += 1;
  }

  // alphas[maxB, maxT, maxU], llForward[maxB],  betas[maxB, maxT, maxU], llBackward[maxB], need mem
  ComputeAlphaKernel<<<1, cuda_thread_num, 0, cuda_stream>>>(log_probs, labels, input_lengths, label_lengths,
                                                             blank_label, input_shape, thread_use_num, cuda_thread_num,
                                                             alphas, llForward);

  ComputeBetaKernel<<<1, cuda_thread_num, 0, cuda_stream>>>(log_probs, labels, input_lengths, label_lengths,
                                                            blank_label, input_shape, thread_use_num, cuda_thread_num,
                                                            betas, llBackward);
}
template CUDA_LIB_EXPORT void RnntLossForward<float>(const float *log_probs, const int32_t *labels,
                                                     const int32_t *input_lengths, const int32_t *label_lengths,
                                                     const int *blank_label, const size_t *input_shape, int32_t *costs,
                                                     float *grads, const size_t num_count, uint32_t device_id,
                                                     cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void RnntLossForward<half>(const half *log_probs, const int32_t *labels,
                                                    const int32_t *input_lengths, const int32_t *label_lengths,
                                                    const int *blank_label, const size_t *input_shape, int32_t *costs,
                                                    half *grads, const size_t num_count, uint32_t device_id,
                                                    cudaStream_t cuda_stream);
