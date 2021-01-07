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
#include <math.h>
#include <string.h>
#include "nnacl/fp32_grad/batch_norm.h"

void sumSpatialBatch(const float *in, int size, int ch, float *out) {
  memset(out, 0, ch * sizeof(float));
  for (int i = 0; i < size; i++) {
    const float *ptr = in + (i * ch);
    for (int c = 0; c < ch; c++) {
      out[c] += ptr[c];
    }
  }
}

void backwardX(const float *restrict in, const float *restrict dout, const float *restrict scale, int size,
               int channels, float *restrict mean, float *restrict invar, float *restrict dxhathat_sum,
               float *restrict dxhat_sum, float *out) {
  const float N = (size);
  for (int i = 0; i < size; i++) {
    for (int f = 0; f < channels; f++) {
      int ix = i * channels + f;
      float x_hat = (in[ix] - mean[f]) * invar[f];
      float dx_hat = dout[ix] * scale[f];
      dxhat_sum[f] += dx_hat;
      dxhathat_sum[f] += dx_hat * x_hat;
    }
  }
  for (int i = 0; i < size; i++) {
    for (int f = 0; f < channels; f++) {
      int ix = i * channels + f;
      float x_hat = (in[ix] - mean[f]) * invar[f];
      float dx_hat = dout[ix] * scale[f];
      out[ix] = 1.0f / N * (invar[f]) * (N * dx_hat - dxhat_sum[f] - x_hat * dxhathat_sum[f]);
    }
  }
}

void backwardScale(const float *x, const float *mean, const float *invar, const float *delta, int batch, int n,
                   int size, float *scale_updates) {
  memset(scale_updates, 0, n * sizeof(float));
  for (int b = 0; b < batch; ++b) {
    for (int i = 0; i < size; ++i) {
      for (int f = 0; f < n; ++f) {
        int index = (b * size + i) * n + f;
        float x_norm = (x[index] - mean[f]) * invar[f];
        scale_updates[f] += (delta[index] * x_norm);
      }
    }
  }
}

void var2Invar(float *save_var, int size, float eps) {
  for (int i = 0; i < size; i++) {
    save_var[i] = 1.0f / sqrt(save_var[i] + eps);
  }
}

float sumSpatialBatchCh(const float *in, int size, int channels, int ch) {
  float out = 0.f;
  for (int i = 0; i < size; i++) {
    out += in[i * channels + ch];
  }
  return out;
}

void sumSpatialBatchChLine(const float *restrict in, int size, int channels, int id, float *restrict out) {
  int ch = id * CLINE;
  for (int i = 0; i < size; i++) {
    for (int c = 0; c < CLINE; c++) {
      out[ch + c] += in[i * channels + ch + c];
    }
  }
}

float backwardScaleCh(const float *restrict x, const float *delta, float mean, float invar, int size, int channels,
                      int ch) {
  float scale_update = 0.f;
  for (int i = 0; i < size; i++) {
    int index = i * channels + ch;
    float x_norm = (x[index] - mean) * invar;
    scale_update += (delta[index] * x_norm);
  }
  return scale_update;
}

void backwardScaleChLine(const float *restrict x, const float *delta, float *mean, float *invar, int size, int channels,
                         int id, float *restrict dscale) {
  int ch = id * CLINE;
  memset(dscale + ch, 0, CLINE * sizeof(float));
  for (int i = 0; i < size; i++) {
    for (int c = 0; c < CLINE; c++) {
      int index = i * channels + ch + c;
      float x_norm = (x[index] - mean[ch + c]) * invar[ch + c];
      dscale[ch + c] += (delta[index] * x_norm);
    }
  }
}

void backwardXCh(const float *in, const float *dout, float scale, int size, int channels, int ch, float mean,
                 float invar, float *out) {
  const float N = (size);
  float dxhat_sum = 0.f;
  float dxhathat_sum = 0.f;
  for (int i = 0; i < size; i++) {
    int ix = i * channels + ch;
    float x_hat = (in[ix] - mean) * invar;
    float dx_hat = dout[ix] * scale;
    dxhat_sum += dx_hat;
    dxhathat_sum += dx_hat * x_hat;
  }
  for (int i = 0; i < size; i++) {
    int ix = i * channels + ch;
    float x_hat = (in[ix] - mean) * invar;
    float dx_hat = dout[ix] * scale;
    out[ix] = 1.0f / N * invar * (N * dx_hat - dxhat_sum - x_hat * dxhathat_sum);
  }
}

void backwardXChLine(const float *restrict in, const float *restrict dout, const float *restrict scale, int size,
                     int channels, int id, const float *restrict mean, const float *restrict invar,
                     float *restrict out) {
  int ch = id * CLINE;
  const float N = (size);
  float dxhat_sum[CLINE] = {0.f};
  float dxhathat_sum[CLINE] = {0.f};
  const float *invarp = invar + ch;
  const float *scalep = scale + ch;
  const float *meanp = mean + ch;
  for (int i = 0; i < size; i++) {
    for (int c = 0; c < CLINE; c++) {
      int ix = i * channels + ch + c;
      float x_hat = (in[ix] - meanp[c]) * invarp[c];
      float dx_hat = dout[ix] * scalep[c];
      dxhat_sum[c] += dx_hat;
      dxhathat_sum[c] += dx_hat * x_hat;
    }
  }
#ifdef __clang__
#pragma clang loop vectorize(assume_safety)
#endif
  for (int i = 0; i < size; i++) {
    for (int c = 0; c < CLINE; c++) {
      const int ix = i * channels + ch + c;
      const float x_hat = (in[ix] - meanp[c]) * invarp[c];
      const float dx_hat = dout[ix] * scalep[c];
      out[ix] = 1.0f / N * invarp[c] * (N * dx_hat - dxhat_sum[c] - x_hat * dxhathat_sum[c]);
    }
  }
}

void backwardAll(const float *restrict in, const float *restrict yt, const float *restrict mean,
                 const float *restrict invar, const float *restrict scale, int size, int ch, float *restrict dxhat_sum,
                 float *restrict dxhathat_sum, float *restrict dbias, float *restrict dscale, float *restrict dx) {
  float N = (float)size;
  for (int i = 0; i < size; i++) {
    for (int c = 0; c < ch; c++) {
      int ix = i * ch + c;
      dbias[c] += yt[ix];
      // dscale
      float x_hat = (in[ix] - mean[c]) * invar[c];
      dscale[c] += (yt[ix] * x_hat);
      // dx_1
      float dx_hat = yt[ix] * scale[c];
      dxhat_sum[c] += dx_hat;
      dxhathat_sum[c] += dx_hat * x_hat;
    }
  }
  for (int i = 0; i < size; i++) {
    for (int c = 0; c < ch; c++) {
      // dx_2
      int ix = i * ch + c;
      float x_hat = (in[ix] - mean[c]) * invar[c];
      float dx_hat = yt[ix] * scale[c];
      dx[ix] = 1.0f / N * (invar[c]) * (N * dx_hat - dxhat_sum[c] - x_hat * dxhathat_sum[c]);
    }
  }
}
