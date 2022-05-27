#include "median_impl.cuh"
#include <iostream>
#include <vector>

constexpr int WARP_SIZE = 32;
constexpr int MAX_THREAD = 1024;
constexpr int RADIX_BITS = 2;
constexpr int RADIX_SIZE = 4;
constexpr int RADIX_MASK = (RADIX_SIZE - 1);


__device__ __forceinline__ unsigned int ACTIVE_MASK()
{
#if !defined(USE_ROCM)
    return __activemask();
#else
// will be ignored anyway
    return 0xffffffff;
#endif
}

#if defined(USE_ROCM)
__device__ __forceinline__ unsigned long long int WARP_BALLOT(int predicate)
{
return __ballot(predicate);
}
#else
__device__ __forceinline__ unsigned int WARP_BALLOT(int predicate, unsigned int mask = 0xffffffff)
{
#if !defined(USE_ROCM)
    return __ballot_sync(mask, predicate);
#else
    return __ballot(predicate);
#endif
}
#endif

template <typename T, typename=std::enable_if_t<std::is_integral<T>::value>>
static __device__ __host__ T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

/**
   Computes ceil(a / b) * b; i.e., rounds up `a` to the next highest
   multiple of b
*/
template <typename T>
static __device__ __host__ T round_up(T a, T b) {
  return ceil_div(a, b) * b;
}

template <typename T>
struct Bitfield {};

template <>
struct Bitfield<unsigned int> {
  static __device__ unsigned int GetBitfield(unsigned int val, int pos, int len) {
#if !defined(__CUDA_ARCH__)
    pos &= 0xff;
    len &= 0xff;

    unsigned int m = (1u << len) - 1u;
    return (val >> pos) & m;
#else
    unsigned int ret;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(ret) : "r"(val), "r"(pos), "r"(len));
    return ret;
#endif
  }

  static __device__ unsigned int SetBitfield(unsigned int val, unsigned int to_insert, int pos, int len) {
#if !defined(__CUDA_ARCH__)
    pos &= 0xff;
    len &= 0xff;

    unsigned int m = (1u << len) - 1u;
    to_insert &= m;
    to_insert <<= pos;
    m <<= pos;

    return (val & ~m) | to_insert;
#else
    unsigned int ret;
    asm("bfi.b32 %0, %1, %2, %3, %4;" :
        "=r"(ret) : "r"(to_insert), "r"(val), "r"(pos), "r"(len));
    return ret;
#endif
  }
};

template <>
struct Bitfield<uint64_t> {
  static __device__ uint64_t GetBitfield(uint64_t val, int pos, int len) {
#if !defined(__CUDA_ARCH__)
    pos &= 0xff;
    len &= 0xff;

    uint64_t m = (1u << len) - 1u;
    return (val >> pos) & m;
#else
    uint64_t ret;
    asm("bfe.u64 %0, %1, %2, %3;" : "=l"(ret) : "l"(val), "r"(pos), "r"(len));
    return ret;
#endif
  }

  static __device__ uint64_t SetBitfield(uint64_t val, uint64_t to_insert, int pos, int len) {
#if !defined(__CUDA_ARCH__)
    pos &= 0xff;
    len &= 0xff;

    uint64_t m = (1u << len) - 1u;
    to_insert &= m;
    to_insert <<= pos;
    m <<= pos;

    return (val & ~m) | to_insert;
#else
    uint64_t ret;
    asm("bfi.b64 %0, %1, %2, %3, %4;" :
        "=l"(ret) : "l"(to_insert), "l"(val), "r"(pos), "r"(len));
    return ret;
#endif
  }
};

template <typename T>
struct MedianTypeConfig {};

template <>
struct MedianTypeConfig<float> {
  typedef uint32_t RadixType;

  // Converts a float to an integer representation with the same sorting
  static inline __device__ RadixType Convert(float v) {
    RadixType x = __float_as_int(v);
    RadixType mask = (x & 0x80000000) ? 0xffffffff : 0x80000000;

    return (v == v) ? (x ^ mask) : 0xffffffff;
  }

  static inline __device__ float Deconvert(RadixType v) {
    RadixType mask = (v & 0x80000000) ? 0x80000000 : 0xffffffff;

    return __int_as_float(v ^ mask);
  }
};

template <>
struct MedianTypeConfig<uint8_t> {
  typedef uint32_t RadixType;

  static inline __device__ RadixType Convert(uint8_t v) {
    return v;
  }

  static inline __device__ uint8_t Deconvert(RadixType v) {
    return v;
  }
};

template <>
struct MedianTypeConfig<int8_t> {
  typedef uint32_t RadixType;

  static inline __device__ RadixType Convert(int8_t v) {
    return 128u + v;
  }

  static inline __device__ int8_t Deconvert(RadixType v) {
    return v - 128;
  }
};

template <>
struct MedianTypeConfig<int16_t> {
  typedef uint32_t RadixType;

  static inline __device__ RadixType Convert(int16_t v) {
    static_assert(sizeof(short) == 2, "");
    return 32768u + v;
  }

  static inline __device__ int16_t Deconvert(RadixType v) {
    return v - 32768;
  }
};

template <>
struct MedianTypeConfig<int32_t> {
  typedef uint32_t RadixType;

  static inline __device__ RadixType Convert(int32_t v) {
    static_assert(sizeof(int) == 4, "");
    return 2147483648u + v;
  }

  static inline __device__ int32_t Deconvert(RadixType v) {
    return v - 2147483648u;
  }
};

template <>
struct MedianTypeConfig<int64_t> {
  typedef uint64_t RadixType;

  static inline __device__ RadixType Convert(int64_t v) {
    static_assert(sizeof(int64_t) == 8, "");
    return 9223372036854775808ull + v;
  }

  static inline __device__ int64_t Deconvert(RadixType v) {
    return v - 9223372036854775808ull;
  }
};

template <>
struct MedianTypeConfig<double> {
  typedef uint64_t RadixType;

  static inline __device__ RadixType Convert(double v) {
    RadixType x = __double_as_longlong(v);
    RadixType mask = -((x >> 63)) | 0x8000000000000000;
    return (v == v) ? (x ^ mask) : 0xffffffffffffffff;
  }

  static inline __device__ double Deconvert(RadixType v) {
    RadixType mask = ((v >> 63) - 1) | 0x8000000000000000;
    return __longlong_as_double(v ^ mask);
  }
};

#if 0
template <>
struct MedianTypeConfig<at::Half> {
  typedef uint32_t RadixType;

  static inline __device__ RadixType Convert(at::Half v) {
#if defined(__CUDA_ARCH__) || defined(USE_ROCM)
    RadixType x = __half_as_ushort(v);
    RadixType mask = (x & 0x00008000) ? 0x0000ffff : 0x00008000;
    return (v == v) ? (x ^ mask) : 0xffff;
#else
    assert(false);
    return 0u;
#endif
  }

  static inline __device__ at::Half Deconvert(RadixType v) {
#if defined(__CUDA_ARCH__) || defined(USE_ROCM)
    RadixType mask = (v & 0x00008000) ? 0x00008000 : 0x0000ffff;
    return __ushort_as_half(v ^ mask);
#else
    assert(false);
    return static_cast<at::Half>(0);
#endif
  }
};

template <>
struct MedianTypeConfig<at::BFloat16> {
  typedef uint32_t RadixType;

  static inline __device__ RadixType Convert(at::BFloat16 v) {
    RadixType x = v.x;
    RadixType mask = (x & 0x00008000) ? 0x0000ffff : 0x00008000;
    return (v == v) ? (x ^ mask) : 0xffff;
  }

  static inline __device__ at::BFloat16 Deconvert(RadixType v) {
    RadixType mask = (v & 0x00008000) ? 0x00008000 : 0x0000ffff;
    at::BFloat16 r;
    r.x = (v ^ mask);
    return r;
  }
};
#endif

// This function counts the distribution of all input values in a
// slice we are selecting by radix digit at `radix_digit_pos`, but only
// those that pass the filter `((v & desired_mask) == desired)`.
// This produces and broadcasts the seen counts for a single block only.
// `smem` must have at least `RadixSize` elements.
template <typename T, typename R_T, typename S, int RadixSize, int RadixBits>
__device__ void CountRadixUsingMask(
    int counts[RadixSize],
    int *smem,
    R_T desired,
    R_T desired_mask,
    int radix_digit_pos,
    S size,
    S stride,
    const T* data) {
  // Clear out per-thread counts from a previous round
#pragma unroll
  for (int i = 0; i < RadixSize; ++i) {
    counts[i] = 0;
  }

  if (threadIdx.x < RadixSize) {
    smem[threadIdx.x] = 0;
  }
  __syncthreads();

  // Scan over all the data. Upon a read, the warp will accumulate
  // counts per each digit in the radix using warp voting.
  for (S i = threadIdx.x; i < size; i += blockDim.x) {
    R_T val = MedianTypeConfig<T>::Convert(data[i * stride]);

    bool hasVal = ((val & desired_mask) == desired);
    R_T digit_in_radix = Bitfield<R_T>::GetBitfield(val, radix_digit_pos, RadixBits);

#pragma unroll
    for (uint32_t j = 0; j < RadixSize; ++j) {
      bool vote = hasVal && (digit_in_radix == j);
#if defined(USE_ROCM)
      counts[j] += __popcll(WARP_BALLOT(vote));
#else
      counts[j] += __popc(WARP_BALLOT(vote, ACTIVE_MASK()));
#endif
    }
  }

  // Now, for each warp, sum values
  // if (getLaneId() == 0) {
  if (threadIdx.x % 32 == 0) {
#pragma unroll
    for (uint32_t i = 0; i < RadixSize; ++i) {
      atomicAdd(&smem[i], counts[i]);
    }
  }

  __syncthreads();

  // For each thread, read in the total counts
#pragma unroll
  for (uint32_t i = 0; i < RadixSize; ++i) {
    counts[i] = smem[i];
  }

  __syncthreads();
}

// This finds the unique value `v` that matches the pattern
// ((v & desired) == desired_mask) in our sorted int format
template <typename T, typename R_T, typename S>
__device__ T FindPattern(T* smem, const T* data, S size, S stride,
                         R_T desired, R_T desired_mask) {
  if (threadIdx.x < 2) {
    smem[threadIdx.x] = static_cast<T>(0);
  }
  __syncthreads();

  // All threads participate in the loop, in order to sync on the flag
  S size_round = round_up(size, static_cast<S>(blockDim.x));
  for (S i = threadIdx.x; i < size_round; i += blockDim.x) {
    bool in_range = (i < size);
    T v = in_range ? data[i * stride] : static_cast<T>(0);

    if (in_range && ((MedianTypeConfig<T>::Convert(v) & desired_mask) == desired)) {
      // There should not be conflicts if we are using FindPattern,
      // since the result is unique
      smem[0] = static_cast<T>(1);
      smem[1] = v;
    }

    __syncthreads();

    T found = smem[0];
    T val = smem[1];

    __syncthreads();

    if (found != static_cast<T>(0)) {
      return val;
    }
  }

  return static_cast<T>(0);
}

// Returns the top-Kth element found in the data using radix selection
template <typename T, typename R_T, typename S>
__device__ void RadixSelect(const T* data, S kth, bool largest, S size, S stride, int* smem, T* top_k) {
  // Per-thread buckets into which we accumulate digit counts in our
  // radix
  int counts[RADIX_SIZE];

  // We only consider elements x such that (x & desired_mask) == desired
  // Initially, we consider all elements of the array, so the above
  // statement is true regardless of input.
  R_T desired = 0;
  R_T desired_mask = 0;

  int k = kth;

  // We start at the most significant digit in our radix, scanning
  // through to the least significant digit
  for (int digit_pos = sizeof(T) * 8 - RADIX_BITS; digit_pos >= 0; digit_pos -= RADIX_BITS) {
    // Count radix distribution for the current position and reduce
    // across all threads
    CountRadixUsingMask<T, R_T, S, RADIX_SIZE, RADIX_BITS>(
        counts,
        smem,
        desired,
        desired_mask,
        digit_pos,
        size,
        stride,
        data);

    auto found_unique = [&](int i, int count) -> bool {
      /* All threads have the same value in counts here, so all */
      /* threads will return from the function. */
      if (count == 1 && k == 1) {
        /* There is a unique answer. */
        desired = Bitfield<R_T>::SetBitfield(desired, i, digit_pos, RADIX_BITS);
        desired_mask = Bitfield<R_T>::SetBitfield(desired_mask, RADIX_MASK, digit_pos, RADIX_BITS);

        /* The answer is now the unique element v such that: */
        /* (v & desired_mask) == desired */
        /* However, we do not yet know what the actual element is. We */
        /* need to perform a search through the data to find the */
        /* element that matches this pattern. */
        *top_k = FindPattern<T, R_T, S>((T*)smem, data, size, stride, desired, desired_mask);
        return true;
      }
      return false;
    };
    auto found_non_unique = [&](int i, int count) -> bool {
      if (count >= k) {
        desired = Bitfield<R_T>::SetBitfield(desired, i, digit_pos, RADIX_BITS);
        desired_mask = Bitfield<R_T>::SetBitfield(desired_mask, RADIX_MASK, digit_pos, RADIX_BITS);

        /* The top-Kth element v must now be one such that: */
        /* (v & desired_mask == desired) */
        /* but we haven't narrowed it down; we must check the next */
        /* least-significant digit */
        return true;
      }
      k -= count;
      return false; // continue the loop
    };

    // All threads participate in the comparisons below to know the
    // final result
    if (largest) {
      // Process in descending order
#pragma unroll
      for (int i = RADIX_SIZE - 1; i >= 0; --i) {
        int count = counts[i];
        if (found_unique(i, count)) {
          return;
        }
        if (found_non_unique(i, count)) {
          break;
        }
      }
    } else {
      // Process in ascending order
#pragma unroll
      for (int i = 0; i < RADIX_SIZE; ++i) {
        int count = counts[i];
        if (found_unique(i, count)) {
          return;
        }
        if (found_non_unique(i, count)) {
          break;
        }
      }
    }
  }

  // There is no unique result, but there is a non-unique result
  // matching `desired` exactly
  *top_k = MedianTypeConfig<T>::Deconvert(desired);
}


template <typename T, typename S>
__global__ void MedianKernel(const T *input, T *output, S *indices, S size, S num, S stride, bool global_median) {
  // Shared memory for the subroutine RadixSelect. Note that RadixSelect Converts the
  // floating point type to int with the same relative ordering.
  __shared__ int smem[WARP_SIZE]; // one per each warp, up to warp limit

  S slice = blockIdx.y * gridDim.x + blockIdx.x;
  if (slice >= num) {
    return;
  }

  S offset_y = size * gridDim.x;

  // For median, if we found nan set k to last index so the computed value
  // is nan, otherwise set k to the middle element of the non-nan values
  S k = (size - 1) / 2;

  // Find the median
  T median = static_cast<T>(0);
  RadixSelect<T, typename MedianTypeConfig<T>::RadixType, S>(
      input + blockIdx.y * offset_y + blockIdx.x,
      k + 1,
      false,
      size,
      stride,
      smem,
      &median);

  output[slice] = median;

  if (!global_median) {
    // Find the index of the median value in the slice
    for (S i = threadIdx.x; i < size; i += blockDim.x) {
      T val = input[blockIdx.y * offset_y + blockIdx.x + i * stride];
      if (val == median) {
        indices[slice] = i;
        break;
      }
    }
  }
}


template <typename T, typename S>
void Median(const T *input_value, T *output, S *indices, const std::vector<int64_t> input_shape, const int64_t axis,
            bool global_median, cudaStream_t cuda_stream) {
  dim3 threads, grids;
  size_t i = 0;
  for (; i < static_cast<size_t>(axis); i++) {
    grids.y *= input_shape[i];
  }
  size_t size = input_shape[axis];
  for (i = axis + 1; i < input_shape.size(); i++) {
    grids.x *= input_shape[i];
  }
  threads.x = std::min(round_up(static_cast<int>(size), WARP_SIZE), MAX_THREAD);

  S num = grids.y * grids.x;
  S stride = grids.x;

  MedianKernel<T, S><<<grids, threads, 0, cuda_stream>>>(input_value, output, indices, size,
                                                         num, stride, global_median);
  return;
}

template CUDA_LIB_EXPORT void Median<int16_t, int64_t>(const int16_t *input_value, int16_t *output, int64_t *indices,
                                                       const std::vector<int64_t> input_shape, const int64_t axis,
                                                       bool global_median, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Median<int32_t, int64_t>(const int32_t *input_value, int32_t *output, int64_t *indices,
                                                       const std::vector<int64_t> input_shape, const int64_t axis,
                                                       bool global_median, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Median<int64_t, int64_t>(const int64_t *input_value, int64_t *output, int64_t *indices,
                                                       const std::vector<int64_t> input_shape, const int64_t axis,
                                                       bool global_median, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Median<float, int64_t>(const float *input_value, float *output, int64_t *indices,
                                                     const std::vector<int64_t> input_shape, const int64_t axis,
                                                     bool global_median, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Median<double, int64_t>(const double *input_value, double *output, int64_t *indices,
                                                      const std::vector<int64_t> input_shape, const int64_t axis,
                                                      bool global_median, cudaStream_t cuda_stream);
