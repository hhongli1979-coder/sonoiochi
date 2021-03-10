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

#include "kernel/fp32_grad/conv_filter_grad.h"
#include <string.h>
#include "nnacl/fp32_grad/gemm.h"
#include "nnacl/fp32_grad/pack_ext.h"

int ConvFilterGrad(float *x_addr, float *dy_addr, float *dw_addr, float *workspace, int ws_size, int nweights,
                   int chunk, ConvParameter *conv_param) {
  int i, j;
  int in_ch = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int batch = conv_param->output_batch_;
  int out_ch = conv_param->output_channel_;
  int groups = conv_param->group_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;

  int m = out_h * out_w;
  int n = k_h * k_w * in_ch / groups;
  int k = out_ch / groups;

  float *mat_workspace = workspace + ws_size;
  // zero out pointer
  memset(dw_addr, 0, nweights * sizeof(float));
  for (i = 0; i < batch; ++i) {
    for (j = 0; j < groups; ++j) {
      for (int ci = 0; ci < m; ci += chunk) {
        int real_chunk = MSMIN(m - ci, chunk);
        float *mat_a = dy_addr + (i * groups) * m * k + j * (out_ch / groups) + ci * out_ch;
        float *mat_b = workspace;
        float *mat_c = dw_addr + j * nweights / groups;
        float *im = x_addr + (i * in_ch * in_h * in_w) + j * (in_ch / groups);
        memset(mat_b, 0, n * real_chunk * sizeof(float));
        RollingIm2ColPackUnitFp32(im, conv_param, mat_b, real_chunk, ci);
        GemmMatmul(1, 0, k, n, real_chunk, 1, mat_a, out_ch, mat_b, n, 1, mat_c, n, mat_workspace);
      }
    }
  }
  return NNACL_OK;
}
