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

#ifdef ENABLE_X86_64_SSE
#include <nmmintrin.h>
#include "nnacl/pack.h"
#include "nnacl/fp32/common_func.h"

void PackNHWCToNCHWFp32(const void *src, void *dst, int batches, int plane, int channel) {
  int hw8 = plane / C8NUM * C8NUM;
  int c8 = channel / C8NUM * C8NUM;
  int batch = plane * channel;
  for (int n = 0; n < batches; n++) {
    const float *src_batch = (const float *)src + n * batch;
    float *dst_batch = (float *)dst + n * batch;
    int hw = 0;
    for (; hw < hw8; hw += C8NUM) {
      int c = 0;
      for (; c < c8; c += C8NUM) {
        const float *src_ptr = src_batch + hw * channel + c;
        float *dst_ptr = dst_batch + c * plane + hw;

        __m128 v0_ma = _mm_loadu_ps(src_ptr);
        __m128 v1_ma = _mm_loadu_ps(src_ptr + channel);
        __m128 v2_ma = _mm_loadu_ps(src_ptr + 2 * channel);
        __m128 v3_ma = _mm_loadu_ps(src_ptr + 3 * channel);

        __m128 v4_ma = _mm_unpacklo_ps(v0_ma, v1_ma);
        __m128 v5_ma = _mm_unpackhi_ps(v0_ma, v1_ma);
        __m128 v6_ma = _mm_unpacklo_ps(v2_ma, v3_ma);
        __m128 v7_ma = _mm_unpackhi_ps(v2_ma, v3_ma);

        __m128 v8_ma = _mm_movelh_ps(v4_ma, v6_ma);
        __m128 v9_ma = _mm_movehl_ps(v6_ma, v4_ma);
        __m128 v10_ma = _mm_movelh_ps(v5_ma, v7_ma);
        __m128 v11_ma = _mm_movehl_ps(v7_ma, v5_ma);

        _mm_storeu_ps(dst_ptr, v8_ma);
        _mm_storeu_ps(dst_ptr + plane, v9_ma);
        _mm_storeu_ps(dst_ptr + 2 * plane, v10_ma);
        _mm_storeu_ps(dst_ptr + 3 * plane, v11_ma);

        v0_ma = _mm_loadu_ps(src_ptr + C4NUM);
        v1_ma = _mm_loadu_ps(src_ptr + channel + C4NUM);
        v2_ma = _mm_loadu_ps(src_ptr + 2 * channel + C4NUM);
        v3_ma = _mm_loadu_ps(src_ptr + 3 * channel + C4NUM);

        v4_ma = _mm_unpacklo_ps(v0_ma, v1_ma);
        v5_ma = _mm_unpackhi_ps(v0_ma, v1_ma);
        v6_ma = _mm_unpacklo_ps(v2_ma, v3_ma);
        v7_ma = _mm_unpackhi_ps(v2_ma, v3_ma);

        v8_ma = _mm_movelh_ps(v4_ma, v6_ma);
        v9_ma = _mm_movehl_ps(v6_ma, v4_ma);
        v10_ma = _mm_movelh_ps(v5_ma, v7_ma);
        v11_ma = _mm_movehl_ps(v7_ma, v5_ma);

        _mm_storeu_ps(dst_ptr + C4NUM * plane, v8_ma);
        _mm_storeu_ps(dst_ptr + (C4NUM + 1) * plane, v9_ma);
        _mm_storeu_ps(dst_ptr + (C4NUM + 2) * plane, v10_ma);
        _mm_storeu_ps(dst_ptr + (C4NUM + 3) * plane, v11_ma);

        v0_ma = _mm_loadu_ps(src_ptr + C4NUM * channel);
        v1_ma = _mm_loadu_ps(src_ptr + (C4NUM + 1) * channel);
        v2_ma = _mm_loadu_ps(src_ptr + (C4NUM + 2) * channel);
        v3_ma = _mm_loadu_ps(src_ptr + (C4NUM + 3) * channel);

        v4_ma = _mm_unpacklo_ps(v0_ma, v1_ma);
        v5_ma = _mm_unpackhi_ps(v0_ma, v1_ma);
        v6_ma = _mm_unpacklo_ps(v2_ma, v3_ma);
        v7_ma = _mm_unpackhi_ps(v2_ma, v3_ma);

        v8_ma = _mm_movelh_ps(v4_ma, v6_ma);
        v9_ma = _mm_movehl_ps(v6_ma, v4_ma);
        v10_ma = _mm_movelh_ps(v5_ma, v7_ma);
        v11_ma = _mm_movehl_ps(v7_ma, v5_ma);

        _mm_storeu_ps(dst_ptr + C4NUM, v8_ma);
        _mm_storeu_ps(dst_ptr + plane + C4NUM, v9_ma);
        _mm_storeu_ps(dst_ptr + 2 * plane + C4NUM, v10_ma);
        _mm_storeu_ps(dst_ptr + 3 * plane + C4NUM, v11_ma);

        v0_ma = _mm_loadu_ps(src_ptr + C4NUM * channel + C4NUM);
        v1_ma = _mm_loadu_ps(src_ptr + (C4NUM + 1) * channel + C4NUM);
        v2_ma = _mm_loadu_ps(src_ptr + (C4NUM + 2) * channel + C4NUM);
        v3_ma = _mm_loadu_ps(src_ptr + (C4NUM + 3) * channel + C4NUM);

        v4_ma = _mm_unpacklo_ps(v0_ma, v1_ma);
        v5_ma = _mm_unpackhi_ps(v0_ma, v1_ma);
        v6_ma = _mm_unpacklo_ps(v2_ma, v3_ma);
        v7_ma = _mm_unpackhi_ps(v2_ma, v3_ma);

        v8_ma = _mm_movelh_ps(v4_ma, v6_ma);
        v9_ma = _mm_movehl_ps(v6_ma, v4_ma);
        v10_ma = _mm_movelh_ps(v5_ma, v7_ma);
        v11_ma = _mm_movehl_ps(v7_ma, v5_ma);

        _mm_storeu_ps(dst_ptr + C4NUM * plane + C4NUM, v8_ma);
        _mm_storeu_ps(dst_ptr + (C4NUM + 1) * plane + C4NUM, v9_ma);
        _mm_storeu_ps(dst_ptr + (C4NUM + 2) * plane + C4NUM, v10_ma);
        _mm_storeu_ps(dst_ptr + (C4NUM + 3) * plane + C4NUM, v11_ma);
      }

      for (; c < channel; c++) {
        const float *src_ptr = src_batch + hw * channel + c;
        float *dst_ptr = dst_batch + c * plane + hw;
        for (size_t i = 0; i < C8NUM; i++) {
          dst_ptr[i] = src_ptr[i * channel];
        }
      }
    }
    for (; hw < plane; hw++) {
      const float *src_ptr = src_batch + hw * channel;
      float *dst_ptr = dst_batch + hw;
      for (size_t i = 0; i < channel; i++) {
        dst_ptr[i * plane] = src_ptr[i];
      }
    }
  }
  return;
}

void PostFuncBiasReluC4(float *dst, const float *src, const float *bias, size_t oc4div, size_t oc4mod,
                        size_t plane_size, size_t plane_stride, size_t relu_type) {
  int hw4 = plane_size / C4NUM;
  int hw2 = plane_size / C2NUM;
  int c4 = oc4div / C4NUM;
  int output_channel = oc4div + oc4mod;
  plane_stride = plane_size + plane_stride / (C4NUM + sizeof(float));

  int c1 = 0;
  for (; c1 < c4; c1 += C4NUM) {
    float *ch_ptr = dst + c1 * C4NUM * sizeof(float);
    const float *hw_ptr = src + c1 * plane_stride * C4NUM * sizeof(float);

    __m128 bias0_ma, bias1_ma, bias2_ma, bias3_ma;
    if (bias != NULL) {
      bias0_ma = _mm_load_ps1(bias + c1 * sizeof(float));
      bias1_ma = _mm_load_ps1(bias + (c1 + 1) * sizeof(float));
      bias2_ma = _mm_load_ps1(bias + (c1 + 2) * sizeof(float));
      bias3_ma = _mm_load_ps1(bias + (c1 + 3) * sizeof(float));
    }

    int hw = 0;
    // 16 loop
    for (; hw < hw4; hw += C4NUM) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM * sizeof(float));
      __m128 v1_ma = _mm_loadu_ps(hw_ptr + (hw + 1) * C4NUM * sizeof(float));
      __m128 v2_ma = _mm_loadu_ps(hw_ptr + (hw + 2) * C4NUM * sizeof(float));
      __m128 v3_ma = _mm_loadu_ps(hw_ptr + (hw + 3) * C4NUM * sizeof(float));

      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias0_ma);
        v1_ma = _mm_add_ps(v1_ma, bias1_ma);
        v2_ma = _mm_add_ps(v2_ma, bias2_ma);
        v3_ma = _mm_add_ps(v3_ma, bias3_ma);
      }

      __m128 zero_ma = _mm_setzero_ps();
      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        v0_ma = _mm_max_ps(zero_ma, v0_ma);
        v1_ma = _mm_max_ps(zero_ma, v1_ma);
        v2_ma = _mm_max_ps(zero_ma, v2_ma);
        v3_ma = _mm_max_ps(zero_ma, v3_ma);

        if (relu_type == ActType_Relu6) {
          __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
          v0_ma = _mm_min_ps(const_ma, v0_ma);
          v1_ma = _mm_min_ps(const_ma, v1_ma);
          v2_ma = _mm_min_ps(const_ma, v2_ma);
          v3_ma = _mm_min_ps(const_ma, v3_ma);
        }
      }
      _mm_storeu_ps(ch_ptr + hw * output_channel * sizeof(float), v0_ma);
      _mm_storeu_ps(ch_ptr + (hw + 1) * output_channel * sizeof(float), v1_ma);
      _mm_storeu_ps(ch_ptr + (hw + 2) * output_channel * sizeof(float), v2_ma);
      _mm_storeu_ps(ch_ptr + (hw + 3) * output_channel * sizeof(float), v3_ma);
    }

    // c2 loop
    for (; hw < hw2; hw += C2NUM) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM * sizeof(float));
      __m128 v1_ma = _mm_loadu_ps(hw_ptr + (hw + 1) * C4NUM * sizeof(float));

      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias0_ma);
        v1_ma = _mm_add_ps(v1_ma, bias1_ma);
      }

      __m128 zero_ma = _mm_setzero_ps();
      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        v0_ma = _mm_max_ps(zero_ma, v0_ma);
        v1_ma = _mm_max_ps(zero_ma, v1_ma);

        if (relu_type == ActType_Relu6) {
          __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
          v0_ma = _mm_min_ps(const_ma, v0_ma);
          v1_ma = _mm_min_ps(const_ma, v1_ma);
        }
      }
      _mm_storeu_ps(ch_ptr + hw * output_channel * C4NUM, v0_ma);
      _mm_storeu_ps(ch_ptr + (hw + 1) * output_channel * C4NUM, v1_ma);
    }

    // c1 loop
    for (; hw < plane_size; ++hw) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM * sizeof(float));
      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias0_ma);
      }
      __m128 zero_ma = _mm_setzero_ps();
      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        v0_ma = _mm_max_ps(zero_ma, v0_ma);

        if (relu_type == ActType_Relu6) {
          __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
          v0_ma = _mm_min_ps(const_ma, v0_ma);
        }
      }
      _mm_storeu_ps(ch_ptr + hw * output_channel * sizeof(float), v0_ma);
    }
  }

  if (oc4mod > 0) {
    int hw = 0;
    float *ch_ptr = dst + c4 * C4NUM * sizeof(float);
    const float *hw_ptr = src + c4 * plane_stride * C4NUM * sizeof(float);
    for (int i = 0; i < oc4mod; ++i) {
      __m128 bias0_ma = _mm_load_ss(bias + c4 * C4NUM + i * sizeof(float));
      for (; hw < plane_size; ++hw) {
        __m128 v0_ma = _mm_load_ss(hw_ptr + hw * C4NUM * sizeof(float) + i * sizeof(float));
        v0_ma = _mm_add_ss(v0_ma, bias0_ma);
        if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
          __m128 zero_ma = _mm_setzero_ps();
          v0_ma = _mm_max_ss(zero_ma, v0_ma);

          if (relu_type == ActType_Relu6) {
            __m128 const_ma = _mm_set_ss(6.0f);
            v0_ma = _mm_min_ss(const_ma, v0_ma);
          }
        }
        _mm_store_ss(ch_ptr + hw * output_channel * sizeof(float) + i * sizeof(float), v0_ma);
      }
    }
  }

  if (oc4mod > 0) {
    int hw = 0;
    float *ch_ptr = dst + c4 * C4NUM * sizeof(float);
    const float *hw_ptr = src + c4 * plane_stride * C4NUM * sizeof(float);
        if (oc4mod == 1) {
          __m128 bias0_ma = _mm_load_ss(bias + c4 * C4NUM);
      for (;hw < plane_size; ++hw) {
        __m128 v0_ma = _mm_load_ss(hw_ptr + hw * C4NUM * sizeof(float));
        v0_ma = _mm_add_ss(v0_ma, bias0_ma);
        if(relu_type == ActType_Relu || relu_type == ActType_Relu6) {
          __m128 zero_ma = _mm_setzero_ps();
          v0_ma = _mm_max_ss(zero_ma, v0_ma);

          if(relu_type == ActType_Relu6) {
            __m128 const_ma = _mm_set_ss(6.0f);
            v0_ma = _mm_min_ss(const_ma, v0_ma);
          }
        }
        _mm_store_ss(ch_ptr + hw * output_channel * , v0_ma);
      }
    } else if(oc4mod ==2) {
      double *bias_d = (double *)bias +c4 * C4NUM;
      __m128d bias0_ma = _mm_load_sd(bias_d);
      __m128 bias_ma = _mm_castpd_ps(bias0_ma);
      for(;hw < plane_size; ++hw) {
        __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM * sizeof(float));
        v0_ma = _mm_add_ps(v0_ma, bias_ma);
        if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
          __m128 zero_ma = _mm_setzero_ps();
          v0_ma = _mm_max_ps(zero_ma, v0_ma);
          if (relu_type == ActType_Relu6) {
            __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
            v0_ma = _mm_min_ps(const_ma, v0_ma);
          }
        }
        __m128d vd_ma = _mm_castps_pd(v0_ma);
        double* dst_d = (double *)ch_ptr + hw * output_channel * C4NUM;
        _mm_store_sd(dst_d, vd_ma);
      }
    } else if (oc4mod == 3) {
      double *bias_d = (double *)bias + c4 * C4NUM;
      __m128d bias0_ma = _mm_load_sd(bias_d);
      __m128 tmp_ma = _mm_load_ss(bias + c4 * sizeof(float) + 2 * sizeof(float));
      __m128 bias_ma = _mm_castpd_ps(bias0_ma);
      for(;hw < plane_size; ++hw) {
        __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM * sizeof(float));
        v0_ma = _mm_add_ps(v0_ma, bias_ma);
        if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
          __m128 zero_ma = _mm_setzero_ps();
          v0_ma = _mm_max_ps(zero_ma, v0_ma);
          if (relu_type == ActType_Relu6) {
            __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
            v0_ma = _mm_min_ps(const_ma, v0_ma);
          }
        }
        __m128d vd_ma = _mm_castps_pd(v0_ma);
        _mm_store_sd(ch_ptr + hw * output_channel * C4NUM, vd_ma);
        v0_ma = _mm_movehl_ps(v0_ma, v0_ma);
        _mm_store_ss(ch_ptr + hw * output_channel * C4NUM + 2 * C4NUM, v0_ma);
      }
    }
  }
}
#endif
