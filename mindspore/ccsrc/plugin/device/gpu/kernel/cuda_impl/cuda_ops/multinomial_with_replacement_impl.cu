#include "multinomial_with_replacement_impl.cuh"
#include <algorithm>

template <typename T, typename S>
inline T Floor(const T &num, const S &unit) {
  return static_cast<T>(num / unit);
}

template <typename T, typename S>
inline T Ceil(const T &num, const S &unit) {
  return static_cast<T>((num + unit - 1) / unit);
}

__global__ void InitWRandStateKernel(int seed, int num, curandState *state) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num; i += blockDim.x * gridDim.x) {
    curand_init(seed, i, 0, &state[i]);
  }
}

void InitWRandState(int seed, int num, curandState *state, const uint32_t &device_id, cudaStream_t stream) {
  InitWRandStateKernel<<<CUDA_BLOCKS(device_id, (num + 127) / 128), CUDA_THREADS(device_id), 0, stream>>>(seed, num, state);
}

template <typename T>
__global__ void CheckZeroKernel(const size_t distributions, const size_t categories, const T *input, T *out) {
  out[0] = 0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (distributions); pos += blockDim.x * gridDim.x) {
    if (input[(1 + pos) * categories - 1] <= static_cast<T>(0)) {
      out[0] = 1;
    }
  }
  return;
}

template <typename T>
void CheckZero(const size_t distributions, const size_t categories, const T *input, T *output,
               const uint32_t &device_id, cudaStream_t cuda_stream) {
  CheckZeroKernel<<<CUDA_BLOCKS(device_id, distributions), CUDA_THREADS(device_id), 0, cuda_stream>>>(distributions, categories, input, output);
}

template <typename T>
__global__ void CheckNonNegKernel(const size_t size, const T *input, T *out) {
  out[0] = 0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (size); pos += blockDim.x * gridDim.x) {
    if (input[pos] < static_cast<T>(0)) {
      out[0] = 1;
    }
  }
  return;
}

template <typename T>
void CheckNonNeg(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  CheckNonNegKernel<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
}

template <typename T>
__device__ int BinarySearchForMultinomialWithReplacement(T *start_addr, int size, T rand) {
  int start = 0;
  int end = size;
  while (end - start > 0) {
    int mid = start + (end - start) / 2;
    T mid_val = start_addr[mid];
    if (mid_val < rand) {
      start = mid + 1;
    } else {
      end = mid;
    }
  }
  if (start == size) {
    start = size - 1;
  }
  return start;
}

template <typename T>
__global__ void MultinomialWithReplacementKernel(int row, int col, T *probs, curandState *state, int64_t num_sample, int64_t *output) {
  // Load the probs to shared memory.
  extern __shared__ float accum_probs[];
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int probs_base_index = gid * col;
  if (probs_base_index >= row * col) {
    return;
  }
  
  int shm_base_index = threadIdx.x * col;
  accum_probs[shm_base_index] = probs[probs_base_index];
  for (int i = 1; i < col; i++) {
    probs_base_index++;
    accum_probs[shm_base_index + i] = accum_probs[shm_base_index + i - 1] + static_cast<float>(probs[probs_base_index]);
  }
  __syncthreads();

  // Probs normalization.
  float max_probs = accum_probs[shm_base_index + col - 1];
  for (int i = 0; i < col; i++) {
    accum_probs[shm_base_index + i] /= max_probs;
  }
  __syncthreads();

  // Sample.
  int output_base_index = gid * num_sample;
  auto local_state = state[gid];
  for (int i = 0; i < num_sample; i++) {
    float rand = curand_uniform(&local_state);
    output[output_base_index + i] = BinarySearchForMultinomialWithReplacement(&accum_probs[shm_base_index], col, rand);
  }
  state[gid] = local_state;
}

template <typename T>
void MultinomialWithReplacement(int row, int col, T *probs, curandState *rand_state, int64_t num_sample, int64_t *output, const uint32_t &device_id, cudaStream_t stream) {
  // Every block process several rows. It depends on shared memory usage.
  int block_dim = CUDA_THREADS(device_id);
  int grid_dim = Ceil(row, block_dim);
  int shm_size = block_dim * col * sizeof(float);
  MultinomialWithReplacementKernel<<<CUDA_BLOCKS(device_id, grid_dim), CUDA_THREADS(device_id), shm_size, stream>>>(row, col, probs, rand_state, num_sample, output);
}

template CUDA_LIB_EXPORT void MultinomialWithReplacement<float>(int row, int col, float *probs, curandState *rand_state,
                                                 int64_t num_sample, int64_t *output, const uint32_t &device_id, cudaStream_t stream);
template CUDA_LIB_EXPORT void MultinomialWithReplacement<double>(int row, int col, double *probs, curandState *rand_state,
                                                 int64_t num_sample, int64_t *output, const uint32_t &device_id, cudaStream_t stream);
template CUDA_LIB_EXPORT void MultinomialWithReplacement<half>(int row, int col, half *probs, curandState *rand_state,
                                                 int64_t num_sample, int64_t *output, const uint32_t &device_id, cudaStream_t stream);                                              

template CUDA_LIB_EXPORT void CheckNonNeg<float>(const size_t size, const float *input, float *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CheckNonNeg<double>(const size_t size, const double *input, double *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CheckNonNeg<half>(const size_t size, const half *input, half *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);                                                                                              
template CUDA_LIB_EXPORT void CheckZero<float>(const size_t distributions, const size_t categories, const float *input,
                                               float *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CheckZero<double>(const size_t distributions, const size_t categories, const double *input,
                                               double *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CheckZero<half>(const size_t distributions, const size_t categories, const half *input,
                                               half *output, const uint32_t &device_id, cudaStream_t cuda_stream);                                             