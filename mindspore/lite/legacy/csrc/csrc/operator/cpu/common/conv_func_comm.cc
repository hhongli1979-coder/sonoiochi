/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "csrc/operator/cpu/common/conv_func_comm.h"

namespace mindspore {
namespace predict_c {
#ifndef MS_USE_NEON
#ifndef MS_USE_SSE

void MSMatrixSub(float *C, const float *A, const float *B, size_t widthC4, size_t cStride, size_t aStride,
                 size_t bStride, size_t height) {
  for (size_t y = 0; y < height; ++y) {
    auto a = A + aStride * y;
    auto b = B + bStride * y;
    auto c = C + cStride * y;
    for (size_t x = 0; x < widthC4; ++x) {
      for (int j = 0; j < 4; ++j) {
        c[4 * x + j] = a[4 * x + j] - b[4 * x + j];
      }
    }
  }
}

void MSMatrixAdd(float *C, const float *A, const float *B, size_t widthC4, size_t cStride, size_t aStride,
                 size_t bStride, size_t height) {
  for (size_t y = 0; y < height; ++y) {
    auto a = A + aStride * y;
    auto b = B + bStride * y;
    auto c = C + cStride * y;
    for (size_t x = 0; x < widthC4; ++x) {
      for (int j = 0; j < 4; ++j) {
        c[4 * x + j] = a[4 * x + j] + b[4 * x + j];
      }
    }
  }
}

void MSConvSlideWindowBorder(float *dst, const float *src, const float *weight, size_t src_depth_quad,
                             size_t src_depth_step, size_t fw, size_t fh, size_t weight_y_step, size_t weight_z_step,
                             size_t dilateX_step, size_t dilateY_step, float *alpha) {
  size_t sz, fx, fy;
  for (int i = 0; i < 4; ++i) {
    dst[i] = 0.0f;
  }
  for (sz = 0; sz < src_depth_quad; ++sz) {
    const float *src_z = src + sz * src_depth_step;
    const float *weight_z = weight + sz * weight_z_step;
    for (fy = 0; fy < fh; ++fy) {
      const float *src_y = src_z + fy * dilateY_step;
      const float *weight_y = weight_z + fy * weight_y_step;
      for (fx = 0; fx < fw; ++fx) {
        const float *weight_x = weight_y + 16 * fx;
        const float *src_x = src_y + fx * dilateX_step;
        for (int i = 0; i < 4; ++i) {
          int j = 0;
          for (; j < 4; ++j) {
            dst[j] += src_x[i] * weight_x[4 * i + j];
          }
        }
      }
    }
  }
}

void MSConvSlideWindowMiddle(float *dst, const float *src, const float *weight, size_t width, size_t src_w_setup,
                             size_t src_depth_quad, size_t src_depth_step, size_t fw, size_t fh, size_t dilateX_step,
                             size_t dilateY_step, float *alpha) {
  size_t dx, sz, fx, fy;
  for (dx = 0; dx < width; ++dx) {
    float *dst_x = dst + dx * 4;
    dst_x[0] = 0.0f;
    dst_x[1] = 0.0f;
    dst_x[2] = 0.0f;
    dst_x[3] = 0.0f;
    const float *src_dx = src + src_w_setup * dx;
    for (sz = 0; sz < src_depth_quad; ++sz) {
      const float *src_z = src_dx + sz * src_depth_step;
      const float *weight_z = weight + sz * fh * fw * 16;
      for (fy = 0; fy < fh; ++fy) {
        const float *src_y = src_z + fy * dilateY_step;
        const float *weight_y = weight_z + fy * fw * 16;
        for (fx = 0; fx < fw; ++fx) {
          const float *weight_x = weight_y + 16 * fx;
          const float *src_x = src_y + fx * dilateX_step;
          for (int i = 0; i < 4; ++i) {
            int j = 0;
            for (; j < 4; ++j) {
              dst_x[j] += src_x[i] * weight_x[4 * i + j];
            }
          }
        }
      }
    }
  }
}
void MSGemmFloatCommon_4(float *dst, const float *src, const float *weight, size_t src_depth_quad, size_t dst_step,
                         size_t dst_depth_quad, size_t width, size_t weight_depth_offset) {
  size_t dx, sz, dz;
  auto src_depth_step = 4 * width;
  for (dz = 0; dz < dst_depth_quad; ++dz) {
    float *dst_z = dst + dz * dst_step;
    auto weight_dz = weight + dz * (src_depth_quad * 16 + weight_depth_offset);
    for (dx = 0; dx < width; ++dx) {
      float *dst_x = dst_z + dx * 4;
      dst_x[0] = 0.0f;
      dst_x[1] = 0.0f;
      dst_x[2] = 0.0f;
      dst_x[3] = 0.0f;
      const float *src_dx = src + 4 * dx;
      for (sz = 0; sz < src_depth_quad; ++sz) {
        const float *src_z = src_dx + sz * src_depth_step;
        const float *weight_z = weight_dz + sz * 16;
        for (int i = 0; i < 4; ++i) {
          for (int j = 0; j < 4; ++j) {
            dst_x[j] += src_z[i] * weight_z[4 * i + j];
          }
        }
      }
    }
  }
}

#endif

void MSConvRunForUnitDepthWise(float *dst, const float *src, const float *weight, size_t fw, size_t fh,
                               size_t weight_y_step, size_t dilateX_step, size_t dilateY_step) {
  size_t fx, fy;
  Float4 dstValue(0.0f);
  const float *src_z = src;
  const float *weight_z = weight;
  for (fy = 0; fy < fh; ++fy) {
    const float *src_y = src_z + fy * dilateY_step;
    const float *weight_y = weight_z + fy * weight_y_step;
    for (fx = 0; fx < fw; ++fx) {
      const float *weight_x = weight_y + 4 * fx;
      const float *src_x = src_y + fx * dilateX_step;
      dstValue = dstValue + Float4::GetValue(src_x) * Float4::GetValue(weight_x);
    }
  }
  Float4::SetValue(dst, dstValue);
}

void MSConvRunForLineDepthwise(float *dst, const float *src, const float *weight, size_t width, size_t src_w_setup,
                               size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step, size_t height,
                               size_t srcHStep, size_t dstHStep) {
  size_t dx, fx, fy;
  for (int y = 0; y < height; ++y) {
    auto srcY = src + y * srcHStep;
    auto dstY = dst + y * dstHStep;
    for (dx = 0; dx < width; ++dx) {
      float *dst_x = dstY + dx * 4;
      Float4 dstValue(0.0f);
      const float *src_z = srcY + src_w_setup * dx;
      const float *weight_z = weight;
      for (fy = 0; fy < fh; ++fy) {
        const float *src_y = src_z + fy * dilateY_step;
        const float *weight_y = weight_z + fy * fw * 4;
        for (fx = 0; fx < fw; ++fx) {
          const float *weight_x = weight_y + 4 * fx;
          const float *src_x = src_y + fx * dilateX_step;
          dstValue = dstValue + Float4::GetValue(src_x) * Float4::GetValue(weight_x);
        }
      }
      Float4::SetValue(dst_x, dstValue);
    }
  }
}

void MSGemmFloatUnit_4(float *dstOrigin, const float *src, const float *weight, size_t src_depth_quad, size_t dst_step,
                       size_t dst_depth_quad, size_t weight_depth_offset) {
  MSGemmFloatCommon_4(dstOrigin, src, weight, src_depth_quad, dst_step, dst_depth_quad, CONVOLUTION_TILED_NUMBER,
                      weight_depth_offset);
}
void MSGemmFloatOne_4(float *dstOrigin, const float *src, const float *weight, size_t src_depth_quad, size_t dst_step,
                      size_t dst_depth_quad, size_t weight_depth_offset) {
  MSGemmFloatCommon_4(dstOrigin, src, weight, src_depth_quad, dst_step, dst_depth_quad, 1, weight_depth_offset);
}

void MSDeconvRunForUnitDepthWise(const float *dst, float *src, const float *weight, size_t fw, size_t fh,
                                 size_t weight_y_step, size_t dilateX_step, size_t dilateY_step) {
  size_t fx, fy;
  float *src_z = src;
  const float *weight_z = weight;
  Float4 dstV = Float4::GetValue(dst);
  for (fy = 0; fy < fh; ++fy) {
    float *src_y = src_z + fy * dilateY_step;
    const float *weight_y = weight_z + fy * weight_y_step;
    for (fx = 0; fx < fw; ++fx) {
      Float4 weight_x = Float4::GetValue(weight_y + 4 * fx);
      Float4 src_x = Float4::GetValue(src_y + fx * dilateX_step);
      Float4::SetValue(src_y + fx * dilateX_step, src_x + weight_x * dstV);
    }
  }
}

void MSMatrixProd(float *C, const float *A, const float *B, size_t widthC4, size_t cStride, size_t aStride,
                  size_t bStride, size_t height) {
  for (int y = 0; y < height; ++y) {
    auto a = A + aStride * y;
    auto b = B + bStride * y;
    auto c = C + cStride * y;
    for (int x = 0; x < widthC4; ++x) {
      auto aV = Float4::GetValue(a + 4 * x);
      auto bV = Float4::GetValue(b + 4 * x);
      Float4::SetValue(c + 4 * x, aV * bV);
    }
  }
}

#endif

void MSDeconvRunForLineDepthwise(const float *dst, float *src, const float *weight, size_t width, size_t src_w_setup,
                                 size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step) {
  size_t dx;
  for (dx = 0; dx < width; ++dx) {
    const float *dst_x = dst + dx * 4;
    float *src_dx = src + src_w_setup * dx;
    MSDeconvRunForUnitDepthWise(dst_x, src_dx, weight, fw, fh, fw * 4, dilateX_step, dilateY_step);
  }
}

void MSMatrixAddCommon(float *C, const float *A, const float *B, size_t width, size_t cStride, size_t aStride,
                       size_t bStride, size_t height) {
  int widthC4 = width / 4;
  if (widthC4 > 0) {
    MSMatrixAdd(C, A, B, widthC4, cStride, aStride, bStride, height);
    width = width - 4 * widthC4;
    C = C + widthC4 * 4;
    A = A + widthC4 * 4;
    B = B + widthC4 * 4;
  }
  if (width > 0) {
    for (int y = 0; y < height; ++y) {
      auto a = A + aStride * y;
      auto b = B + bStride * y;
      auto c = C + cStride * y;
      for (int x = 0; x < width; ++x) {
        c[x] = a[x] + b[x];
      }
    }
  }
}

void MSMatrixProdCommon(float *C, const float *A, const float *B, size_t width, size_t cStride, size_t aStride,
                        size_t bStride, size_t height) {
  int widthC4 = (int)width / 4;
  if (widthC4 > 0) {
    MSMatrixProd(C, A, B, widthC4, cStride, aStride, bStride, height);
    width = width - 4 * widthC4;
    C = C + widthC4 * 4;
    A = A + widthC4 * 4;
    B = B + widthC4 * 4;
  }
  if (width > 0) {
    for (int y = 0; y < height; ++y) {
      auto a = A + aStride * y;
      auto b = B + bStride * y;
      auto c = C + cStride * y;
      for (int x = 0; x < width; ++x) {
        c[x] = b[x] * a[x];
      }
    }
  }
}

}  // namespace predict_c
}  // namespace mindspore
