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
  int hw8 = plane_size / C8NUM * C8NUM;
  int hw4 = plane_size / C4NUM * C4NUM;
  int hw2 = plane_size / C2NUM * C2NUM;
  int output_channel = oc4div + oc4mod;
  plane_stride = plane_size + plane_stride / (C4NUM * sizeof(float));

  int c1 = 0;
  for (; c1 < oc4div; c1 += C4NUM) {
    float *ch_ptr = dst + c1;
    const float *hw_ptr = src + c1 * plane_stride;

    __m128 bias_ma;
    if (bias != NULL) {
      bias_ma = _mm_loadu_ps(bias + c1);
    }

    int hw = 0;
    // 32 loop
    for (; hw < hw8; hw += C8NUM) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM);
      __m128 v1_ma = _mm_loadu_ps(hw_ptr + (hw + 1) * C4NUM);
      __m128 v2_ma = _mm_loadu_ps(hw_ptr + (hw + 2) * C4NUM);
      __m128 v3_ma = _mm_loadu_ps(hw_ptr + (hw + 3) * C4NUM);
      __m128 v4_ma = _mm_loadu_ps(hw_ptr + (hw + 4) * C4NUM);
      __m128 v5_ma = _mm_loadu_ps(hw_ptr + (hw + 5) * C4NUM);
      __m128 v6_ma = _mm_loadu_ps(hw_ptr + (hw + 6) * C4NUM);
      __m128 v7_ma = _mm_loadu_ps(hw_ptr + (hw + 7) * C4NUM);

      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias_ma);
        v1_ma = _mm_add_ps(v1_ma, bias_ma);
        v2_ma = _mm_add_ps(v2_ma, bias_ma);
        v3_ma = _mm_add_ps(v3_ma, bias_ma);
        v4_ma = _mm_add_ps(v4_ma, bias_ma);
        v5_ma = _mm_add_ps(v5_ma, bias_ma);
        v6_ma = _mm_add_ps(v6_ma, bias_ma);
        v7_ma = _mm_add_ps(v7_ma, bias_ma);
      }

      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        __m128 zero_ma = _mm_setzero_ps();
        v0_ma = _mm_max_ps(zero_ma, v0_ma);
        v1_ma = _mm_max_ps(zero_ma, v1_ma);
        v2_ma = _mm_max_ps(zero_ma, v2_ma);
        v3_ma = _mm_max_ps(zero_ma, v3_ma);
        v4_ma = _mm_max_ps(zero_ma, v4_ma);
        v5_ma = _mm_max_ps(zero_ma, v5_ma);
        v6_ma = _mm_max_ps(zero_ma, v6_ma);
        v7_ma = _mm_max_ps(zero_ma, v7_ma);

        if (relu_type == ActType_Relu6) {
          __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
          v0_ma = _mm_min_ps(const_ma, v0_ma);
          v1_ma = _mm_min_ps(const_ma, v1_ma);
          v2_ma = _mm_min_ps(const_ma, v2_ma);
          v3_ma = _mm_min_ps(const_ma, v3_ma);
          v4_ma = _mm_min_ps(const_ma, v4_ma);
          v5_ma = _mm_min_ps(const_ma, v5_ma);
          v6_ma = _mm_min_ps(const_ma, v6_ma);
          v7_ma = _mm_min_ps(const_ma, v7_ma);
        }
      }
      _mm_storeu_ps(ch_ptr + hw * output_channel, v0_ma);
      _mm_storeu_ps(ch_ptr + (hw + 1) * output_channel, v1_ma);
      _mm_storeu_ps(ch_ptr + (hw + 2) * output_channel, v2_ma);
      _mm_storeu_ps(ch_ptr + (hw + 3) * output_channel, v3_ma);
      _mm_storeu_ps(ch_ptr + (hw + 4) * output_channel, v4_ma);
      _mm_storeu_ps(ch_ptr + (hw + 5) * output_channel, v5_ma);
      _mm_storeu_ps(ch_ptr + (hw + 6) * output_channel, v6_ma);
      _mm_storeu_ps(ch_ptr + (hw + 7) * output_channel, v7_ma);
    }

    // 16 loop
    for (; hw < hw4; hw += C4NUM) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM);
      __m128 v1_ma = _mm_loadu_ps(hw_ptr + (hw + 1) * C4NUM);
      __m128 v2_ma = _mm_loadu_ps(hw_ptr + (hw + 2) * C4NUM);
      __m128 v3_ma = _mm_loadu_ps(hw_ptr + (hw + 3) * C4NUM);

      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias_ma);
        v1_ma = _mm_add_ps(v1_ma, bias_ma);
        v2_ma = _mm_add_ps(v2_ma, bias_ma);
        v3_ma = _mm_add_ps(v3_ma, bias_ma);
      }

      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        __m128 zero_ma = _mm_setzero_ps();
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
      _mm_storeu_ps(ch_ptr + hw * output_channel, v0_ma);
      _mm_storeu_ps(ch_ptr + (hw + 1) * output_channel, v1_ma);
      _mm_storeu_ps(ch_ptr + (hw + 2) * output_channel, v2_ma);
      _mm_storeu_ps(ch_ptr + (hw + 3) * output_channel, v3_ma);
    }

    // c2 loop
    for (; hw < hw2; hw += C2NUM) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM);
      __m128 v1_ma = _mm_loadu_ps(hw_ptr + (hw + 1) * C4NUM);

      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias_ma);
        v1_ma = _mm_add_ps(v1_ma, bias_ma);
      }


      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        __m128 zero_ma = _mm_setzero_ps();
        v0_ma = _mm_max_ps(zero_ma, v0_ma);
        v1_ma = _mm_max_ps(zero_ma, v1_ma);

        if (relu_type == ActType_Relu6) {
          __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
          v0_ma = _mm_min_ps(const_ma, v0_ma);
          v1_ma = _mm_min_ps(const_ma, v1_ma);
        }
      }
      _mm_storeu_ps(ch_ptr + hw * output_channel, v0_ma);
      _mm_storeu_ps(ch_ptr + (hw + 1) * output_channel, v1_ma);
    }

    // c1 loop
    for (; hw < plane_size; ++hw) {
      __m128 v0_ma = _mm_loadu_ps(hw_ptr + hw * C4NUM);
      if (bias != NULL) {
        v0_ma = _mm_add_ps(v0_ma, bias_ma);
      }

      if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
        __m128 zero_ma = _mm_setzero_ps();
        v0_ma = _mm_max_ps(zero_ma, v0_ma);

        if (relu_type == ActType_Relu6) {
          __m128 const_ma = _mm_set_ps(6.0f, 6.0f, 6.0f, 6.0f);
          v0_ma = _mm_min_ps(const_ma, v0_ma);
        }
      }
      _mm_storeu_ps(ch_ptr + hw * output_channel, v0_ma);
    }
  }

  if (oc4mod > 0) {
    int hw = 0;
    float *ch_ptr = dst + oc4div;
    const float *hw_ptr = src + oc4div * plane_stride;
    for (int i = 0; i < oc4mod; ++i) {
      __m128 bias0_ma = _mm_load_ss(bias + oc4div * C4NUM + i);
      for (; hw < plane_size; ++hw) {
        __m128 v0_ma = _mm_load_ss(hw_ptr + hw * C4NUM + i);
        v0_ma = _mm_add_ss(v0_ma, bias0_ma);
        if (relu_type == ActType_Relu || relu_type == ActType_Relu6) {
          __m128 zero_ma = _mm_setzero_ps();
          v0_ma = _mm_max_ss(zero_ma, v0_ma);

          if (relu_type == ActType_Relu6) {
            __m128 const_ma = _mm_set_ss(6.0f);
            v0_ma = _mm_min_ss(const_ma, v0_ma);
          }
        }
        _mm_store_ss(ch_ptr + hw * output_channel + i, v0_ma);
      }
    }
  }
}
#endif
