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


template <>
inline __device__ half LogSumExp(half a, half b) {
  if (a == -half(INFINITY)) {
    return b;
  }
  if (b == -half(INFINITY)) {
    return a;
  }
  if (a > b) {
    return log1p(hexp(b - a)) + a;
  } else {
    return log1p(hexp(a - b)) + b;
  }
}
template <typename T>
inline __device__ T LogSumExp(T a, T b) {
  if (a == -T(INFINITY)) {
    return b;
  }
  if (b == -T(INFINITY)) {
    return a;
  }
  if (a > b) {
    return log1p(expf(b - a)) + a;
  } else {
    return log1p(expf(a - b)) + b;
  }
}
// parallel in B dim
template <typename T>
__global__ void ComputeAlphaKernel(const T *log_probs, const int32_t *labels, const int32_t *input_lengths,
                                   const int32_t *label_lengths, const int blank_label, const int maxB, const int maxT,
                                   const int maxU, const int maxV, const int thread_use_num, const int max_thread_num,
                                   T *alphas, T *llForward) {
  int b = threadIdx.x;

  for (int i = 0; i < thread_use_num; ++i) {
    b = b + i * max_thread_num;
    if (b >= maxB) {
      break;
    }
    const int input_T = input_lengths[b];
    const int U = label_lengths[b] + 1;
    // labels: [maxB, maxU-1], label([maxU-1]) = labels[b, 0] = labels + b * (maxU - 1)
    const int32_t *label = labels + b * (maxU - 1);
    // alphas: [maxB, maxT, maxU], alpha ([maxT, maxU]) = alphas[b, 0, 0] = alphas + b * maxT * maxU;
    // alpha[t,u] = alpha[t * maxU + u]
    T *alpha = alphas + b * maxT * maxU;
    alpha[0] = 0;
    // log_probs: [maxB, maxT, maxU, maxV], log_prob ([maxT, maxU, maxV]) = log_probs[b, 0, 0, 0]
    //  = log_probs + b * maxT * maxU * maxV
    // log_prob[t, u, v] = log_prob[t * maxU * maxV + u * maxV + v]
    const T *log_prob = log_probs + b * maxT * maxU * maxV;

    for (int t = 0; t < input_T; ++t) {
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
    T loglike =
      alpha[(input_T - 1) * maxU + U - 1] + log_prob[(input_T - 1) * maxU * maxV + (U - 1) * maxV + blank_label];
    llForward[b] = loglike;
  }
}

// parallel in B
template <typename T>
__global__ void ComputeBetaKernel(const T *log_probs, const int32_t *labels, const int32_t *input_lengths,
                                  const int32_t *label_lengths, const int blank_label, const int maxB, const int maxT,
                                  const int maxU, const int maxV, const int thread_use_num, const int max_thread_num,
                                  T *betas, T *llBackward) {
  int b = threadIdx.x;

  for (int i = 0; i < thread_use_num; ++i) {
    b = b + i * max_thread_num;
    if (b >= maxB) {
      break;
    }
    const int input_T = input_lengths[b];
    const int U = label_lengths[b] + 1;
    // labels: [maxB, maxU-1], label([maxU-1]) = labels[b, 0] = labels + b * (maxU - 1)
    const int32_t *label = labels + b * (maxU - 1);
    // betas: [maxB, maxT, maxU], beta ([maxT, maxU]) = betas[b, 0, 0] = betas + b * maxT * maxU;
    // beta[t,u] = beta[t * maxU + u]
    T *beta = betas + b * maxT * maxU;
    // log_probs: [maxB, maxT, maxU, maxV], log_prob ([maxT, maxU, maxV]) = log_probs[b, 0, 0, 0]
    //  = log_probs + b * maxT * maxU * maxV
    // log_prob[t, u, v] = log_prob[t * maxU * maxV + u * maxV + v]
    const T *log_prob = log_probs + b * maxT * maxU * maxV;

    // beta[T-1, U-1] = log_prob[T-1, U-1, blank_label];
    beta[(input_T - 1) * maxU + U - 1] = log_prob[(input_T - 1) * maxU * maxV + (U - 1) * maxV + blank_label];

    for (int t = input_T - 1; t >= 0; --t) {
      for (int u = U - 1; u >= 0; --u) {
        if (u == U - 1 && t < input_T - 1) {
          // beta[t, U-1] = beta[t+1, U-1] + log_prob[t, U-1, blank_label];
          beta[t * maxU + U - 1] =
            beta[(t + 1) * maxU + U - 1] + log_prob[t * maxU * maxV + (U - 1) * maxV + blank_label];
        } else if (t == input_T - 1 && u < U - 1) {
          // beta[T-1, u] = beta[T-1, u+1] + log_prob[T-1, u, label[u]];
          beta[(input_T - 1) * maxU + u] =
            beta[(input_T - 1) * maxU + u + 1] + log_probs[(input_T - 1) * maxU * maxV + u * maxV + label[u]];
        } else if (t < input_T - 1 && u < U - 1) {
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
__global__ void ComputeRnntLossGrad(const T *log_probs, const int32_t *labels, const int blank_label, T *alphas,
                                    T *betas, T *llBackward, const int maxB, const int maxT, const int maxU,
                                    const int maxV, const int32_t *input_lengths, const int32_t *label_lengths,
                                    int max_block, int block_use_num, int max_thread, int thread_use_num, T *grads) {
  int s_b = blockIdx.x;
  int s_u_t = threadIdx.x;

  for (int i = 0; i < block_use_num; ++i) {
    int b = s_b + max_block * i;
    T *grad = grads + b * maxT * maxU * maxV;
    const T *beta = betas + b * maxT * maxU;
    const T *alpha = alphas + b * maxT * maxU;
    const int32_t *label = labels + b * (maxU - 1);
    const T *log_prob = log_probs + b * maxT * maxU * maxV;
    const T loglike = llBackward[b];
    const int input_T = input_lengths[b];
    const int U = label_lengths[b] + 1;
    for (int j = 0; j < thread_use_num; ++j) {
      int u_t = s_u_t + max_thread * j;
      int u = u_t % maxU;
      int t = u_t / maxU;
      // grad[t,u,blank]
      if (t == input_T - 1 && u == U - 1) {
        // grad[T-1, U-1, blank] = alpha[T-1, U-1]
        grad[t * maxU * maxV + u * maxV + blank_label] = alpha[t * maxU + u];
      } else if (t < input_T - 1 && u < U) {
        // grad[t, u, blank] = alpha[t, u] + beta[t+1, u]
        grad[t * maxU * maxV + u * maxV + blank_label] = alpha[t * maxU + u] + beta[(t + 1) * maxU + u];
      }
      // grad[t,u,label[u]]
      if (t < input_T && u < U - 1) {
        // grad[t, u, label[u]] = alpha[t, u] + beta[t, u+1]
        grad[t * maxU * maxV + u * maxV + label[u]] = alpha[t * maxU + u] + beta[t * maxU + u + 1];
      }
      // grad[t,u,v]
      if (t < input_T && t < U) {
        for (int v = 0; v < maxV; ++v) {
          T g = grad[t * maxU * maxV + u * maxV + v];
          if (g != 0) {
            // grad[t,u,v] = -exp[log_prob[t,u,v] + g + loglike]
            grad[t * maxU * maxV + u * maxV + v] = -exp(log_prob[t * maxU * maxV + u * maxV + v] + g + loglike);
          }
        }
      }
    }
  }
}

template <typename T>
void RnntLossForward(const T *log_probs, const int32_t *labels, const int32_t *input_lengths,
                     const int32_t *label_lengths, const int blank_label, const int maxB, const int maxT,
                     const int maxU, const int maxV, int32_t *costs, T *grads, T *alphas, T *llforward, T *betas,
                     T *llbackward, uint32_t device_id, cudaStream_t cuda_stream) {
  int cuda_thread_num = CUDA_THREADS_MAXSIZE(device_id, maxB);
  int thread_use_num = (maxB + cuda_thread_num - 1) / cuda_thread_num;

  ComputeAlphaKernel<<<1, cuda_thread_num, 0, cuda_stream>>>(log_probs, labels, input_lengths, label_lengths,
                                                             blank_label, maxB, maxT, maxU, maxV, thread_use_num,
                                                             cuda_thread_num, alphas, llforward);

  ComputeBetaKernel<<<1, cuda_thread_num, 0, cuda_stream>>>(log_probs, labels, input_lengths, label_lengths,
                                                            blank_label, maxB, maxT, maxU, maxV, thread_use_num,
                                                            cuda_thread_num, betas, llbackward);
  // compute grads
  int cuda_block_num = CUDA_BLOCKS(device_id, maxB);
  int block_use_num = (maxB + cuda_block_num - 1) / cuda_block_num;
  cuda_thread_num = CUDA_THREADS_MAXSIZE(device_id, maxT * maxU);
  thread_use_num = (maxT * maxU + cuda_thread_num - 1) / cuda_thread_num;

  ComputeRnntLossGrad<<<cuda_block_num, cuda_thread_num, 0, cuda_stream>>>(
    log_probs, labels, blank_label, alphas, betas, llbackward, maxB, maxT, maxU, maxV, input_lengths, label_lengths,
    cuda_block_num, block_use_num, cuda_thread_num, thread_use_num, grads);
}
template CUDA_LIB_EXPORT void RnntLossForward<float>(const float *log_probs, const int32_t *labels,
                                                     const int32_t *input_lengths, const int32_t *label_lengths,
                                                     const int blank_label, const int maxB, const int maxT,
                                                     const int maxU, const int maxV, int32_t *costs, float *grads,
                                                     float *alphas, float *llforward, float *betas, float *llbackward,
                                                     uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void RnntLossForward<half>(const half *log_probs, const int32_t *labels,
                                                    const int32_t *input_lengths, const int32_t *label_lengths,
                                                    const int blank_label, const int maxB, const int maxT,
                                                    const int maxU, const int maxV, int32_t *costs, half *grads,
                                                    half *alphas, half *llforward, half *betas, half *llbackward,
                                                    uint32_t device_id, cudaStream_t cuda_stream);
