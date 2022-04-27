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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/grid_sampler_grad_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include "include/cuda_fp16.h"

template <typename T>
static __forceinline__ __device__
T grid_sampler_unnormalize_set_grad(T coord, int size,
                                    bool align_corners, T *grad_in) {
  if (align_corners) {
    // unnormalize coord from [-1, 1] to [0, size - 1]
    *grad_in = static_cast<T>(size - 1) / 2;
    return ((coord + 1.f) / 2) * (size - 1);
  } else {
    // unnormalize coord from [-1, 1] to [-0.5, size - 0.5]
    *grad_in = static_cast<T>(size) / 2;
    return ((coord + 1.f) * size - 1) / 2;
  }
}

template <typename T>
static __forceinline__ __device__
T clip_coordinates_set_grad(T in, int clip_limit, T *grad_in) {
  // Note that it is important for the gradient calculation that borders
  // are considered out of bounds.
  if (in <= static_cast<T>(0)) {
    *grad_in = static_cast<T>(0);
    return static_cast<T>(0);
  } else {
    T max = static_cast<T>(clip_limit - 1);
    if (in >= max) {
      *grad_in = static_cast<T>(0);
      return max;
    } else {
      *grad_in = static_cast<T>(1);
      return in;
    }
  }
}

template<typename T>
static __forceinline__ __device__
T safe_downgrade_to_int_range(T x) {
  // -100.0 does not have special meaning. This is just to make sure
  // it's not within_bounds_2d or within_bounds_3d, and does not cause
  // undefined behavior. See #35506.
  if (x > INT_MAX-1 || x < INT_MIN || !::isfinite(static_cast<double>(x)))
    return static_cast<T>(-100.0);
  return x;
}

template <typename T>
static __forceinline__ __device__
T reflect_coordinates_set_grad(T in, int twice_low, int twice_high,
                               T *grad_in) {
  if (twice_low == twice_high) {
    *grad_in = static_cast<T>(0);
    return static_cast<T>(0);
  }
  int grad_in_mult_;
  T min = static_cast<T>(twice_low) / 2;
  T span = static_cast<T>(twice_high - twice_low) / 2;
  in = in - min;
  if (in < static_cast<T>(0)) {
    grad_in_mult_ = -1;
    in = -in;
  } else {
    grad_in_mult_ = 1;
  }
  // `fmod` returns same sign as `in`, which is positive after the `if` above.
  T extra = ::fmod(in, span);
  int flips = static_cast<int>(::floor(in / span));
  if (flips % 2 == 0) {
    *grad_in = static_cast<T>(grad_in_mult_);
    return extra + min;
  } else {
    *grad_in = static_cast<T>(-grad_in_mult_);
    return span - extra + min;
  }
}

static __forceinline__ __device__
bool within_bounds_2d(int h, int w, int H, int W) {
  return h >= 0 && h < H && w >= 0 && w < W;
}

static __forceinline__ __device__
bool within_bounds_3d(int d, int h, int w, int D, int H, int W) {
  return d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W;
}

template<typename T>
static __forceinline__ __device__
void safe_add_2d(T *data, int h, int w,
                 int sH, int sW, int H, int W,
                 T delta,
                 const size_t NC_offset) {
  if (within_bounds_2d(h, w, H, W)) {
    MsAtomicAdd(data + NC_offset + h * sH + w * sW, delta);
  }
}

template<typename T>
static __forceinline__ __device__
void safe_add_3d(T *data, int d, int h, int w,
                 int sD, int sH, int sW, int D, int H, int W,
                 T delta,
                 const size_t NC_offset) {
  if (within_bounds_3d(d, h, w, D, H, W)) {
    MsAtomicAdd(data + NC_offset + d * sD + h * sH + w * sW, delta);
  }
}

// Based on
// https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
template <typename T>
__device__ __forceinline__ static T cubic_convolution1(
    T x,
    T A) {
  return ((A + 2) * x - (A + 3)) * x * x + 1;
}

template <typename T>
__device__ __forceinline__ static T cubic_convolution2(
    T x,
    T A) {
  return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
}

// Clips coordinates to between 0 and clip_limit - 1
template <typename T>
static __forceinline__ __device__
T clip_coordinates(T in, int clip_limit) {
  return ::min(static_cast<T>(clip_limit - 1), ::max(in, static_cast<T>(0)));
}

// Reflects coordinates until they fall between low and high (inclusive).
// The bounds are passed as twice their value so that half-integer values
// can be represented as ints.
template <typename T>
static __forceinline__ __device__
T reflect_coordinates(T in, int twice_low, int twice_high) {
  if (twice_low == twice_high) {
    return static_cast<T>(0);
  }
  T min = static_cast<T>(twice_low) / 2;
  T span = static_cast<T>(twice_high - twice_low) / 2;
  in = ::fabs(in - min);
  // `fmod` returns same sign as `in`, which is positive after the `fabs` above.
  T extra = ::fmod(in, span);
  int flips = static_cast<int>(::floor(in / span));
  if (flips % 2 == 0) {
    return extra + min;
  } else {
    return span - extra + min;
  }
}

template<typename T>
static __forceinline__ __device__
T compute_coordinates(T coord, int size,
                      GridSamplerPaddingMode padding_mode,
                      bool align_corners) {
  if (padding_mode == GridSamplerPaddingMode::BORDER) {
    // clip coordinates to image borders
    coord = clip_coordinates(coord, size);
  } else if (padding_mode == GridSamplerPaddingMode::REFLECTION) {
    // reflect coordinates by image borders
    if (align_corners) {
      coord = reflect_coordinates(coord, 0, 2*(size - 1));
    } else {
      coord = reflect_coordinates(coord, -1, 2*size - 1);
    }
    // clip coordinates to image borders
    coord = clip_coordinates(coord, size);
  }

  coord = safe_downgrade_to_int_range(coord);
  return coord;
}

template<typename T>
static __forceinline__ __device__
T get_value_bounded(
    T *data, T x, T y, int W, int H, int sW, int sH,
    GridSamplerPaddingMode padding_mode,
    bool align_corners) {

  x = compute_coordinates(x, W, padding_mode, align_corners);
  y = compute_coordinates(y, H, padding_mode, align_corners);

  int ix = static_cast<int>(x);
  int iy = static_cast<int>(y);

  if (within_bounds_2d(iy, ix, H, W)) {
    return data[iy * sH + ix * sW];
  }
  return static_cast<T>(0);
}

template<typename T>
static __forceinline__ __device__
void add_value_bounded(
    T* data, T x, T y, int W, int H, int sW, int sH,
    T delta,
    GridSamplerPaddingMode padding_mode,
    bool align_corners,
    const size_t NC_offset) {

  x = compute_coordinates(x, W, padding_mode, align_corners);
  y = compute_coordinates(y, H, padding_mode, align_corners);

  int ix = static_cast<int>(x);
  int iy = static_cast<int>(y);

  safe_add_2d(data, iy, ix, sH, sW, H, W, delta, NC_offset);
}

// Calculate the differential of the cubic convolution, i.e. `d coeff / d x`
template<typename T>
static __forceinline__ __device__
void get_cubic_coefficients_grad(
    T coeffs[4],
    T t) {

  T A = -0.75;

  T x;
  x = -1 - t;  // 1 < x = |-1 - tx| < 2
  coeffs[0] = (-3 * A * x - 10 * A) * x - 8 * A;
  x = -t;     // x = |0 - tx| <= 1
  coeffs[1] = (-3 * (A + 2) * x - 2 * (A + 3)) * x;
  x = 1 - t;  // x = |1 - tx| <= 1
  coeffs[2] = (3 * (A + 2) * x - 2 * (A + 3)) * x;
  x = 2 - t;  // 1 < x = |2 - tx| < 2
  coeffs[3] = (3 * A * x - 10 * A) * x + 8 * A;
}

template <typename T>
__device__ __forceinline__ static void get_cubic_upsampling_coefficients(
    T coeffs[4],
    T t) {
  T A = -0.75;

  T x1 = t;
  coeffs[0] = cubic_convolution2<T>(x1 + 1.0, A);
  coeffs[1] = cubic_convolution1<T>(x1, A);

  // opposite coefficients
  T x2 = 1.0 - t;
  coeffs[2] = cubic_convolution1<T>(x2, A);
  coeffs[3] = cubic_convolution2<T>(x2 + 1.0, A);
}

template <typename T>
static __forceinline__ __device__
T grid_sampler_compute_source_index_set_grad(
    T coord,
    int size,
    GridSamplerPaddingMode padding_mode,
    bool align_corners,
    T *grad_in) {
  T grad_clip, grad_refl;
  coord = grid_sampler_unnormalize_set_grad(coord, size, align_corners, grad_in);
  if (padding_mode == GridSamplerPaddingMode::BORDER) {
    // clip coordinates to image borders
    coord = clip_coordinates_set_grad(coord, size, &grad_clip);
    *grad_in = (*grad_in) * grad_clip;
  } else if (padding_mode == GridSamplerPaddingMode::REFLECTION) {
    // reflect coordinates by image borders
    if (align_corners) {
      coord = reflect_coordinates_set_grad(coord, 0, 2*(size - 1), &grad_refl);
    } else {
      coord = reflect_coordinates_set_grad(coord, -1, 2*size - 1, &grad_refl);
    }
    // clip coordinates to image borders
    coord = clip_coordinates_set_grad(coord, size, &grad_clip);
    *grad_in = (*grad_in) * grad_refl * grad_clip;
  }

  coord = safe_downgrade_to_int_range(coord);
  return coord;
}


template <typename T>
__global__ void GridSampler2DGradKernel(const size_t size, T *grad_addr, T *x_addr,
                                        T *grid_addr, T *dx_addr, T *dgrid_addr,
                                        const size_t C, const size_t inp_H, const size_t inp_W,
                                        const size_t out_H, const size_t out_W,
                                        const size_t inp_sN, const size_t inp_sC,
                                        const size_t inp_sH, const size_t inp_sW,
                                        const size_t grid_sN, const size_t grid_sH,
                                        const size_t grid_sW, const size_t grid_sCoor,
                                        const size_t gInp_sN, const size_t gInp_sC,
                                        const size_t gInp_sH, const size_t gInp_sW,
                                        const size_t gOut_sN, const size_t gOut_sC,
                                        const size_t gOut_sH, const size_t gOut_sW,
                                        const size_t gGrid_sW, GridSamplerInterpolationMode interpolation_mode,
                                        GridSamplerPaddingMode padding_mode, bool align_corners) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < size; index += blockDim.x * gridDim.x) {
    const size_t w = index % out_W;
    const size_t h = (index / out_W) % out_H;
    const size_t n = index / (out_H * out_W);
    const auto grid_offset = n * grid_sN + h * grid_sH + w * grid_sW;

    // get the corresponding input x, y coordinates from grid
    T x = grid_addr[grid_offset];
    T y = grid_addr[grid_offset + grid_sCoor];

    // multipliers for gradients on ix, and iy
    T gix_mult, giy_mult;
    T ix = grid_sampler_compute_source_index_set_grad(x, inp_W, padding_mode, align_corners, &gix_mult);
    T iy = grid_sampler_compute_source_index_set_grad(y, inp_H, padding_mode, align_corners, &giy_mult);

    if (interpolation_mode == GridSamplerInterpolationMode::BILINEAR) {
      // get NE, NW, SE, SW pixel values from (x, y)
      size_t ix_nw = static_cast<size_t>(::floor(ix));
      size_t iy_nw = static_cast<size_t>(::floor(iy));
      size_t ix_ne = ix_nw + 1;
      size_t iy_ne = iy_nw;
      size_t ix_sw = ix_nw;
      size_t iy_sw = iy_nw + 1;
      size_t ix_se = ix_nw + 1;
      size_t iy_se = iy_nw + 1;

      // get surfaces to each neighbor:
      T nw = (ix_se - ix)    * (iy_se - iy);
      T ne = (ix    - ix_sw) * (iy_sw - iy);
      T sw = (ix_ne - ix)    * (iy    - iy_ne);
      T se = (ix    - ix_nw) * (iy    - iy_nw);

      T gix = static_cast<T>(0), giy = static_cast<T>(0);
      T *gOut_ptr_NCHW = grad_addr + n * gOut_sN + h * gOut_sH + w * gOut_sW;
      size_t NC_offset = n * gInp_sN;
      T *inp_ptr_NC = x_addr + n * inp_sN;
      for (size_t c = 0; c < C; ++c, inp_ptr_NC += inp_sC, NC_offset += gInp_sC, gOut_ptr_NCHW += gOut_sC) {
        T gOut = *gOut_ptr_NCHW;

        // calculate and set grad_input. See Note [Passing pointer and offset to fastAtomicAdd].
        safe_add_2d(dx_addr, iy_nw, ix_nw, gInp_sH, gInp_sW, inp_H, inp_W, nw * gOut, NC_offset);
        safe_add_2d(dx_addr, iy_ne, ix_ne, gInp_sH, gInp_sW, inp_H, inp_W, ne * gOut, NC_offset);
        safe_add_2d(dx_addr, iy_sw, ix_sw, gInp_sH, gInp_sW, inp_H, inp_W, sw * gOut, NC_offset);
        safe_add_2d(dx_addr, iy_se, ix_se, gInp_sH, gInp_sW, inp_H, inp_W, se * gOut, NC_offset);

        // calculate grad_grid
        if (within_bounds_2d(iy_nw, ix_nw, inp_H, inp_W)) {
          T nw_val = inp_ptr_NC[iy_nw * inp_sH + ix_nw * inp_sW];
          gix -= nw_val * (iy_se - iy) * gOut;
          giy -= nw_val * (ix_se - ix) * gOut;
        }
        if (within_bounds_2d(iy_ne, ix_ne, inp_H, inp_W)) {
          T ne_val = inp_ptr_NC[iy_ne * inp_sH + ix_ne * inp_sW];
          gix += ne_val * (iy_sw - iy) * gOut;
          giy -= ne_val * (ix - ix_sw) * gOut;
        }
        if (within_bounds_2d(iy_sw, ix_sw, inp_H, inp_W)) {
          T sw_val = inp_ptr_NC[iy_sw * inp_sH + ix_sw * inp_sW];
          gix -= sw_val * (iy - iy_ne) * gOut;
          giy += sw_val * (ix_ne - ix) * gOut;
        }
        if (within_bounds_2d(iy_se, ix_se, inp_H, inp_W)) {
          T se_val = inp_ptr_NC[iy_se * inp_sH + ix_se * inp_sW];
          gix += se_val * (iy - iy_nw) * gOut;
          giy += se_val * (ix - ix_nw) * gOut;
        }
      }

      // assuming grad_grid is contiguous
      // thus we can
      //   1. use index with gGrid_sW to directly compute gGrid_ptr_NHW
      //   2. directly assign to gGrid_ptr_NHW[0], gGrid_ptr_NHW[1]
      T *gGrid_ptr_NHW = dgrid_addr + index * gGrid_sW;
      gGrid_ptr_NHW[0] = gix_mult * gix;
      gGrid_ptr_NHW[1] = giy_mult * giy;
    } else if (interpolation_mode == GridSamplerInterpolationMode::NEAREST) {
      size_t ix_nearest = static_cast<size_t>(::round(ix));
      size_t iy_nearest = static_cast<size_t>(::round(iy));

      // assign nearest neighbor pixel value to output pixel
      T *gOut_ptr_NCHW = grad_addr + n * gOut_sN + h * gOut_sH + w * gOut_sW;
      size_t NC_offset = n * gInp_sN;
      for (size_t c = 0; c < C; ++c, NC_offset += gInp_sC, gOut_ptr_NCHW += gOut_sC) {
        // calculate and set grad_input. See Note [Passing pointer and offset to fastAtomicAdd].
        safe_add_2d(dx_addr, iy_nearest, ix_nearest, gInp_sH, gInp_sW, inp_H, inp_W, *gOut_ptr_NCHW, NC_offset);
      }

      // assuming grad_grid is contiguous
      // thus we can
      //   1. use index with gGrid_sW to directly compute gGrid_ptr_NHW
      //   2. directly assign to gGrid_ptr_NHW[0], gGrid_ptr_NHW[1]
      T *gGrid_ptr_NHW = dgrid_addr + index * gGrid_sW;
      gGrid_ptr_NHW[0] = static_cast<T>(0);
      gGrid_ptr_NHW[1] = static_cast<T>(0);
    } else if (interpolation_mode == GridSamplerInterpolationMode::BICUBIC) {
      ix = grid_sampler_unnormalize_set_grad(x, inp_W, align_corners, &gix_mult);
      iy = grid_sampler_unnormalize_set_grad(y, inp_H, align_corners, &giy_mult);

      T ix_nw = ::floor(ix);
      T iy_nw = ::floor(iy);

      const T tx = ix - ix_nw;
      const T ty = iy - iy_nw;

      T x_coeffs[4];
      T y_coeffs[4];
      T x_coeffs_grad[4];
      T y_coeffs_grad[4];

      get_cubic_upsampling_coefficients<T>(x_coeffs, tx);
      get_cubic_upsampling_coefficients<T>(y_coeffs, ty);
      get_cubic_coefficients_grad<T>(x_coeffs_grad, tx);
      get_cubic_coefficients_grad<T>(y_coeffs_grad, ty);

      T gix = static_cast<T>(0);
      T giy = static_cast<T>(0);

      T *gOut_ptr_NCHW = grad_addr + n * gOut_sN + h * gOut_sH + w * gOut_sW;
      size_t NC_offset = n * gInp_sN;
      T *inp_ptr_NC = x_addr + n * inp_sN;

      for (size_t c = 0; c < C; ++c, gOut_ptr_NCHW += gOut_sC, NC_offset += gInp_sC, inp_ptr_NC+= inp_sC) {
        T gOut = *gOut_ptr_NCHW;

        #pragma unroll 4
        for (size_t i = 0; i < 4; ++i) {
          #pragma unroll 4
          for (size_t j = 0; j < 4; ++j) {
            // set input gradient. See Note [Passing pointer and offset to fastAtomicAdd].
            add_value_bounded<T>(dx_addr, ix_nw - 1 + i, iy_nw - 1 + j, inp_W, inp_H, gInp_sW, gInp_sH,
              gOut * x_coeffs[i] * y_coeffs[j],
              padding_mode,
              align_corners,
              NC_offset);

            // set grid gradient
            T val = get_value_bounded<T>(inp_ptr_NC, ix_nw - 1 + i, iy_nw - 1 + j,
              inp_W, inp_H, inp_sW, inp_sH, padding_mode, align_corners);

            gix -= val * x_coeffs_grad[i] * y_coeffs[j] * gOut;
            giy -= val * y_coeffs_grad[j] * x_coeffs[i] * gOut;
          }
        }
      }

      T *gGrid_ptr_NHW = dgrid_addr + index * gGrid_sW;
      gGrid_ptr_NHW[0] = gix_mult * gix;
      gGrid_ptr_NHW[1] = giy_mult * giy;
    }
  }
}

template <typename T>
CUDA_LIB_EXPORT void GridSampler2DGrad(const size_t size, T *grad_addr, T *x_addr,
                                       T *grid_addr, T *dx_addr, T *dgrid_addr,
                                       const std::vector<size_t> &grad_shape, const std::vector<size_t> &x_shape,
                                       const std::vector<size_t> &grid_shape, const std::vector<size_t> &dx_shape,
                                       const std::vector<size_t> &dgrid_shape, const std::vector<size_t> &grad_stride,
                                       const std::vector<size_t> &x_stride, const std::vector<size_t> &grid_stride,
                                       const std::vector<size_t> &dx_stride, const std::vector<size_t> &dgrid_stride,
                                       int8_t interpolation_mode, int8_t padding_mode, bool align_corners,
                                       cudaStream_t cuda_stream) {
  GridSampler2DGradKernel<<<GET_BLOCKS(size), GET_THREADS_MAXSIZE(size), 0, cuda_stream>>>(
    size, grad_addr, x_addr, grid_addr, dx_addr, dgrid_addr,
    x_shape[1], x_shape[2], x_shape[3],
    grid_shape[1], grid_shape[2],
    x_stride[0], x_stride[1], x_stride[2], x_stride[3],
    grid_stride[0], grid_stride[1], grid_stride[2], grid_stride[3],
    dx_stride[0], dx_stride[1], dx_stride[2], dx_stride[3],
    grad_stride[0], grad_stride[1], grad_stride[2], grad_stride[3],
    dgrid_stride[2],
    static_cast<GridSamplerInterpolationMode>(interpolation_mode),
    static_cast<GridSamplerPaddingMode>(padding_mode),
    align_corners);
}

template CUDA_LIB_EXPORT void GridSampler2DGrad<float>(const size_t size, float *grad_addr, float *x_addr,
                                                       float *grid_addr, float *dx_addr, float *dgrid_addr,
                                                       const std::vector<size_t> &grad_shape,
                                                       const std::vector<size_t> &x_shape,
                                                       const std::vector<size_t> &grid_shape,
                                                       const std::vector<size_t> &dx_shape,
                                                       const std::vector<size_t> &dgrid_shape,
                                                       const std::vector<size_t> &grad_stride,
                                                       const std::vector<size_t> &x_stride,
                                                       const std::vector<size_t> &grid_stride,
                                                       const std::vector<size_t> &dx_stride,
                                                       const std::vector<size_t> &dgrid_stride,
                                                       int8_t interpolation_mode, int8_t padding_mode,
                                                       bool align_corners,
                                                       cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void GridSampler2DGrad<double>(const size_t size, double *grad_addr, double *x_addr,
                                                        double *grid_addr, double *dx_addr, double *dgrid_addr,
                                                        const std::vector<size_t> &grad_shape,
                                                        const std::vector<size_t> &x_shape,
                                                        const std::vector<size_t> &grid_shape,
                                                        const std::vector<size_t> &dx_shape,
                                                        const std::vector<size_t> &dgrid_shape,
                                                        const std::vector<size_t> &grad_stride,
                                                        const std::vector<size_t> &x_stride,
                                                        const std::vector<size_t> &grid_stride,
                                                        const std::vector<size_t> &dx_stride,
                                                        const std::vector<size_t> &dgrid_stride,
                                                        int8_t interpolation_mode, int8_t padding_mode,
                                                        bool align_corners,
                                                        cudaStream_t cuda_stream);


template <typename T>
__global__ void GridSampler3DGradKernel(const size_t size, T *grad_addr, T *x_addr,
                                        T *grid_addr, T *dx_addr, T *dgrid_addr,
                                        const size_t C, const size_t inp_D,
                                        const size_t inp_H, const size_t inp_W,
                                        const size_t out_D, const size_t out_H, const size_t out_W,
                                        const size_t inp_sN, const size_t inp_sC, const size_t inp_sD,
                                        const size_t inp_sH, const size_t inp_sW,
                                        const size_t grid_sN, const size_t grid_sD, const size_t grid_sH,
                                        const size_t grid_sW, const size_t grid_sCoor,
                                        const size_t gInp_sN, const size_t gInp_sC, const size_t gInp_sD,
                                        const size_t gInp_sH, const size_t gInp_sW,
                                        const size_t gOut_sN, const size_t gOut_sC, const size_t gOut_sD,
                                        const size_t gOut_sH, const size_t gOut_sW,
                                        const size_t gGrid_sW, GridSamplerInterpolationMode interpolation_mode,
                                        GridSamplerPaddingMode padding_mode, bool align_corners) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < size; index += blockDim.x * gridDim.x) {
    const size_t w = index % out_W;
    const size_t h = (index / out_W) % out_H;
    const size_t d = (index / (out_H * out_W)) % out_D;
    const size_t n = index / (out_D * out_H * out_W);
    const auto grid_offset = n * grid_sN + d * grid_sD + h * grid_sH + w * grid_sW;

    // get the corresponding input x, y, z coordinates from grid
    T x = grid_addr[grid_offset];
    T y = grid_addr[grid_offset + grid_sCoor];
    T z = grid_addr[grid_offset + 2 * grid_sCoor];

    // multipliers for gradients on ix, iy, and iz
    T gix_mult, giy_mult, giz_mult;
    T ix = grid_sampler_compute_source_index_set_grad(x, inp_W, padding_mode, align_corners, &gix_mult);
    T iy = grid_sampler_compute_source_index_set_grad(y, inp_H, padding_mode, align_corners, &giy_mult);
    T iz = grid_sampler_compute_source_index_set_grad(z, inp_D, padding_mode, align_corners, &giz_mult);

    if (interpolation_mode == GridSamplerInterpolationMode::BILINEAR) {
      // get corner pixel values from (x, y, z)
      // for 4d, we used north-east-south-west
      // for 5d, we add top-bottom
      size_t ix_tnw = static_cast<size_t>(::floor(ix));
      size_t iy_tnw = static_cast<size_t>(::floor(iy));
      size_t iz_tnw = static_cast<size_t>(::floor(iz));

      size_t ix_tne = ix_tnw + 1;
      size_t iy_tne = iy_tnw;
      size_t iz_tne = iz_tnw;

      size_t ix_tsw = ix_tnw;
      size_t iy_tsw = iy_tnw + 1;
      size_t iz_tsw = iz_tnw;

      size_t ix_tse = ix_tnw + 1;
      size_t iy_tse = iy_tnw + 1;
      size_t iz_tse = iz_tnw;

      size_t ix_bnw = ix_tnw;
      size_t iy_bnw = iy_tnw;
      size_t iz_bnw = iz_tnw + 1;

      size_t ix_bne = ix_tnw + 1;
      size_t iy_bne = iy_tnw;
      size_t iz_bne = iz_tnw + 1;

      size_t ix_bsw = ix_tnw;
      size_t iy_bsw = iy_tnw + 1;
      size_t iz_bsw = iz_tnw + 1;

      size_t ix_bse = ix_tnw + 1;
      size_t iy_bse = iy_tnw + 1;
      size_t iz_bse = iz_tnw + 1;

      // get surfaces to each neighbor:
      T tnw = (ix_bse - ix)    * (iy_bse - iy)    * (iz_bse - iz);
      T tne = (ix    - ix_bsw) * (iy_bsw - iy)    * (iz_bsw - iz);
      T tsw = (ix_bne - ix)    * (iy    - iy_bne) * (iz_bne - iz);
      T tse = (ix    - ix_bnw) * (iy    - iy_bnw) * (iz_bnw - iz);
      T bnw = (ix_tse - ix)    * (iy_tse - iy)    * (iz - iz_tse);
      T bne = (ix    - ix_tsw) * (iy_tsw - iy)    * (iz - iz_tsw);
      T bsw = (ix_tne - ix)    * (iy    - iy_tne) * (iz - iz_tne);
      T bse = (ix    - ix_tnw) * (iy    - iy_tnw) * (iz - iz_tnw);

      T gix = static_cast<T>(0), giy = static_cast<T>(0), giz = static_cast<T>(0);
      T *gOut_ptr_NCDHW = grad_addr + n * gOut_sN + d * gOut_sD + h * gOut_sH + w * gOut_sW;
      size_t NC_offset = n * gInp_sN;
      T *inp_ptr_NC = x_addr + n * inp_sN;
      // calculate bilinear weighted pixel value and set output pixel
      for (size_t c = 0; c < C; ++c, gOut_ptr_NCDHW += gOut_sC, NC_offset += gInp_sC, inp_ptr_NC += inp_sC) {
        T gOut = *gOut_ptr_NCDHW;

        // calculate and set grad_input. See Note [Passing pointer and offset to fastAtomicAdd].
        safe_add_3d(dx_addr, iz_tnw, iy_tnw, ix_tnw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tnw * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_tne, iy_tne, ix_tne, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tne * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_tsw, iy_tsw, ix_tsw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tsw * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_tse, iy_tse, ix_tse, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, tse * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_bnw, iy_bnw, ix_bnw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bnw * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_bne, iy_bne, ix_bne, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bne * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_bsw, iy_bsw, ix_bsw, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bsw * gOut,
                    NC_offset);
        safe_add_3d(dx_addr, iz_bse, iy_bse, ix_bse, gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, bse * gOut,
                    NC_offset);

        // calculate grad_grid
        if (within_bounds_3d(iz_tnw, iy_tnw, ix_tnw, inp_D, inp_H, inp_W)) {
          T tnw_val = inp_ptr_NC[iz_tnw * inp_sD + iy_tnw * inp_sH + ix_tnw * inp_sW];
          gix -= tnw_val * (iy_bse - iy)    * (iz_bse - iz)    * gOut;
          giy -= tnw_val * (ix_bse - ix)    * (iz_bse - iz)    * gOut;
          giz -= tnw_val * (ix_bse - ix)    * (iy_bse - iy)    * gOut;
        }
        if (within_bounds_3d(iz_tne, iy_tne, ix_tne, inp_D, inp_H, inp_W)) {
          T tne_val = inp_ptr_NC[iz_tne * inp_sD + iy_tne * inp_sH + ix_tne * inp_sW];
          gix += tne_val * (iy_bsw - iy)    * (iz_bsw - iz)    * gOut;
          giy -= tne_val * (ix    - ix_bsw) * (iz_bsw - iz)    * gOut;
          giz -= tne_val * (ix    - ix_bsw) * (iy_bsw - iy)    * gOut;
        }
        if (within_bounds_3d(iz_tsw, iy_tsw, ix_tsw, inp_D, inp_H, inp_W)) {
          T tsw_val = inp_ptr_NC[iz_tsw * inp_sD + iy_tsw * inp_sH + ix_tsw * inp_sW];
          gix -= tsw_val * (iy - iy_bne)    * (iz_bne - iz)    * gOut;
          giy += tsw_val * (ix_bne - ix)    * (iz_bne - iz)    * gOut;
          giz -= tsw_val * (ix_bne - ix)    * (iy    - iy_bne) * gOut;
        }
        if (within_bounds_3d(iz_tse, iy_tse, ix_tse, inp_D, inp_H, inp_W)) {
          T tse_val = inp_ptr_NC[iz_tse * inp_sD + iy_tse * inp_sH + ix_tse * inp_sW];
          gix += tse_val * (iy - iy_bnw)    * (iz_bnw - iz)    * gOut;
          giy += tse_val * (ix    - ix_bnw) * (iz_bnw - iz)    * gOut;
          giz -= tse_val * (ix    - ix_bnw) * (iy    - iy_bnw) * gOut;
        }
        if (within_bounds_3d(iz_bnw, iy_bnw, ix_bnw, inp_D, inp_H, inp_W)) {
          T bnw_val = inp_ptr_NC[iz_bnw * inp_sD + iy_bnw * inp_sH + ix_bnw * inp_sW];
          gix -= bnw_val * (iy_tse - iy)    * (iz - iz_tse)    * gOut;
          giy -= bnw_val * (ix_tse - ix)    * (iz - iz_tse)    * gOut;
          giz += bnw_val * (ix_tse - ix)    * (iy_tse - iy)    * gOut;
        }
        if (within_bounds_3d(iz_bne, iy_bne, ix_bne, inp_D, inp_H, inp_W)) {
          T bne_val = inp_ptr_NC[iz_bne * inp_sD + iy_bne * inp_sH + ix_bne * inp_sW];
          gix += bne_val * (iy_tsw - iy)    * (iz - iz_tsw)    * gOut;
          giy -= bne_val * (ix    - ix_tsw) * (iz - iz_tsw)    * gOut;
          giz += bne_val * (ix    - ix_tsw) * (iy_tsw - iy)    * gOut;
        }
        if (within_bounds_3d(iz_bsw, iy_bsw, ix_bsw, inp_D, inp_H, inp_W)) {
          T bsw_val = inp_ptr_NC[iz_bsw * inp_sD + iy_bsw * inp_sH + ix_bsw * inp_sW];
          gix -= bsw_val * (iy - iy_tne)    * (iz - iz_tne)    * gOut;
          giy += bsw_val * (ix_tne - ix)    * (iz - iz_tne)    * gOut;
          giz += bsw_val * (ix_tne - ix)    * (iy    - iy_tne) * gOut;
        }
        if (within_bounds_3d(iz_bse, iy_bse, ix_bse, inp_D, inp_H, inp_W)) {
          T bse_val = inp_ptr_NC[iz_bse * inp_sD + iy_bse * inp_sH + ix_bse * inp_sW];
          gix += bse_val * (iy - iy_tnw)    * (iz - iz_tnw)    * gOut;
          giy += bse_val * (ix    - ix_tnw) * (iz - iz_tnw)    * gOut;
          giz += bse_val * (ix    - ix_tnw) * (iy    - iy_tnw) * gOut;
        }
      }

      // assuming grad_grid is contiguous
      // thus we can
      //   1. use index with gGrid_sW to directly compute gGrid_ptr_NDHW
      //   2. directly assign to gGrid_ptr_NDHW[0], gGrid_ptr_NDHW[1], gGrid_ptr_NDHW[2]
      T *gGrid_ptr_NDHW = dgrid_addr + index * gGrid_sW;
      gGrid_ptr_NDHW[0] = gix_mult * gix;
      gGrid_ptr_NDHW[1] = giy_mult * giy;
      gGrid_ptr_NDHW[2] = giz_mult * giz;
    } else if (interpolation_mode == GridSamplerInterpolationMode::NEAREST) {
      auto ix_nearest = static_cast<size_t>(::round(ix));
      auto iy_nearest = static_cast<size_t>(::round(iy));
      auto iz_nearest = static_cast<size_t>(::round(iz));

      // assign nearest neighbor pixel value to output pixel
      T *gOut_ptr_NCDHW = grad_addr + n * gOut_sN + d * gOut_sD + h * gOut_sH + w * gOut_sW;
      size_t NC_offset = n * gInp_sN;
      for (size_t c = 0; c < C; ++c, gOut_ptr_NCDHW += gOut_sC, NC_offset += gInp_sC) {
        // calculate and set grad_input. See Note [Passing pointer and offset to fastAtomicAdd].
        safe_add_3d(dx_addr, iz_nearest, iy_nearest, ix_nearest,
                    gInp_sD, gInp_sH, gInp_sW, inp_D, inp_H, inp_W, *gOut_ptr_NCDHW,
                    NC_offset);
      }
      // assuming grad_grid is contiguous
      // thus we can
      //   1. use index with gGrid_sW to directly compute gGrid_ptr_NDHW
      //   2. directly assign to gGrid_ptr_NDHW[0], gGrid_ptr_NDHW[1], gGrid_ptr_NDHW[2]
      T *gGrid_ptr_NDHW = dgrid_addr + index * gGrid_sW;
      gGrid_ptr_NDHW[0] = static_cast<T>(0);
      gGrid_ptr_NDHW[1] = static_cast<T>(0);
      gGrid_ptr_NDHW[2] = static_cast<T>(0);
    }
  }
}

template <typename T>
CUDA_LIB_EXPORT void GridSampler3DGrad(const size_t size, T *grad_addr, T *x_addr,
                                       T *grid_addr, T *dx_addr, T *dgrid_addr,
                                       const std::vector<size_t> &grad_shape, const std::vector<size_t> &x_shape,
                                       const std::vector<size_t> &grid_shape, const std::vector<size_t> &dx_shape,
                                       const std::vector<size_t> &dgrid_shape, const std::vector<size_t> &grad_stride,
                                       const std::vector<size_t> &x_stride, const std::vector<size_t> &grid_stride,
                                       const std::vector<size_t> &dx_stride, const std::vector<size_t> &dgrid_stride,
                                       int8_t interpolation_mode, int8_t padding_mode, bool align_corners,
                                       cudaStream_t cuda_stream) {
  GridSampler3DGradKernel<<<GET_BLOCKS(size), GET_THREADS_MAXSIZE(size), 0, cuda_stream>>>(
    size, grad_addr, x_addr, grid_addr, dx_addr, dgrid_addr,
    x_shape[1], x_shape[2], x_shape[3], x_shape[4],
    grid_shape[1], grid_shape[2], grid_shape[3],
    x_stride[0], x_stride[1], x_stride[2], x_stride[3], x_stride[4],
    grid_stride[0], grid_stride[1], grid_stride[2], grid_stride[3], grid_stride[4],
    dx_stride[0], dx_stride[1], dx_stride[2], dx_stride[3], dx_stride[4],
    grad_stride[0], grad_stride[1], grad_stride[2], grad_stride[3], grad_stride[4],
    dgrid_stride[3],
    static_cast<GridSamplerInterpolationMode>(interpolation_mode),
    static_cast<GridSamplerPaddingMode>(padding_mode),
    align_corners);
}

template CUDA_LIB_EXPORT void GridSampler3DGrad<float>(const size_t size, float *grad_addr, float *x_addr,
                                                       float *grid_addr, float *dx_addr, float *dgrid_addr,
                                                       const std::vector<size_t> &grad_shape,
                                                       const std::vector<size_t> &x_shape,
                                                       const std::vector<size_t> &grid_shape,
                                                       const std::vector<size_t> &dx_shape,
                                                       const std::vector<size_t> &dgrid_shape,
                                                       const std::vector<size_t> &grad_stride,
                                                       const std::vector<size_t> &x_stride,
                                                       const std::vector<size_t> &grid_stride,
                                                       const std::vector<size_t> &dx_stride,
                                                       const std::vector<size_t> &dgrid_stride,
                                                       int8_t interpolation_mode, int8_t padding_mode,
                                                       bool align_corners,
                                                       cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void GridSampler3DGrad<double>(const size_t size, double *grad_addr, double *x_addr,
                                                        double *grid_addr, double *dx_addr, double *dgrid_addr,
                                                        const std::vector<size_t> &grad_shape,
                                                        const std::vector<size_t> &x_shape,
                                                        const std::vector<size_t> &grid_shape,
                                                        const std::vector<size_t> &dx_shape,
                                                        const std::vector<size_t> &dgrid_shape,
                                                        const std::vector<size_t> &grad_stride,
                                                        const std::vector<size_t> &x_stride,
                                                        const std::vector<size_t> &grid_stride,
                                                        const std::vector<size_t> &dx_stride,
                                                        const std::vector<size_t> &dgrid_stride,
                                                        int8_t interpolation_mode, int8_t padding_mode,
                                                        bool align_corners,
                                                        cudaStream_t cuda_stream);
