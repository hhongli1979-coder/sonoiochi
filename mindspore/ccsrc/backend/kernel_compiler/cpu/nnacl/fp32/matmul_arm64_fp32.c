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
#ifdef ENABLE_ARM64
#include "nnacl/fp32/matmul_fp32.h"

void MatMul4x1Kernel(const float *input, const float *weight, const float *output, const float *bias, size_t deep) {
  // 1: LoopD16, 2: LoopD12, 3: LoopD8, 4: LoopD4, 5: LoopD1, 6: LoopDEnd, 7: LoopDTail, 8: LoopDTailCompute
  // 9: WriteBack
  asm volatile(
    "add x5, %[input], %[deep], LSL #2\n"
    "add x6, %[input], %[deep], LSL #3\n"
    "add x7, x5, %[deep], LSL #3\n"
    "dup v0.2d, xzr\n"
    "dup v1.2d, xzr\n"
    "dup v2.2d, xzr\n"
    "dup v3.2d, xzr\n"
    "subs %[deep], %[deep], #16\n"
    "blt 2f\n"
    "1:\n"  // LoopD16
    "ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [%[input]], #64\n"
    "ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x5], #64\n"
    "ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x6], #64\n"
    "ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x7], #64\n"
    "ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [%[weight]], #64\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v2.4s, v20.4s, v28.4s\n"
    "fmla v3.4s, v24.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v1.4s, v17.4s, v29.4s\n"
    "fmla v2.4s, v21.4s, v29.4s\n"
    "fmla v3.4s, v25.4s, v29.4s\n"
    "fmla v0.4s, v6.4s, v30.4s\n"
    "fmla v1.4s, v18.4s, v30.4s\n"
    "fmla v2.4s, v22.4s, v30.4s\n"
    "fmla v3.4s, v26.4s, v30.4s\n"
    "fmla v0.4s, v7.4s, v31.4s\n"
    "fmla v1.4s, v19.4s, v31.4s\n"
    "fmla v2.4s, v23.4s, v31.4s\n"
    "fmla v3.4s, v27.4s, v31.4s\n"
    "subs %[deep], %[deep], #16\n"
    "bge 1b\n"
    "2:\n"  // LoopD12
    "adds %[deep], %[deep], #16\n"
    "cbz %[deep], 6f\n"
    "cmp %[deep], #12\n"
    "blt 3f\n"
    "ld1 {v4.4s, v5.4s, v6.4s}, [%[input]], #48\n"
    "ld1 {v16.4s, v17.4s, v18.4s}, [x5], #48\n"
    "ld1 {v20.4s, v21.4s, v22.4s}, [x6], #48\n"
    "ld1 {v24.4s, v25.4s, v26.4s}, [x7], #48\n"
    "ld1 {v28.4s, v29.4s, v30.4s}, [%[weight]], #48\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v2.4s, v20.4s, v28.4s\n"
    "fmla v3.4s, v24.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v1.4s, v17.4s, v29.4s\n"
    "fmla v2.4s, v21.4s, v29.4s\n"
    "fmla v3.4s, v25.4s, v29.4s\n"
    "fmla v0.4s, v6.4s, v30.4s\n"
    "fmla v1.4s, v18.4s, v30.4s\n"
    "fmla v2.4s, v22.4s, v30.4s\n"
    "fmla v3.4s, v26.4s, v30.4s\n"
    "sub %[deep], %[deep], #12\n"
    "b 7f\n"
    "3:\n"  // LoopD8
    "cmp %[deep], #8\n"
    "blt 4f\n"
    "ld1 {v4.4s, v5.4s}, [%[input]], #32\n"
    "ld1 {v16.4s, v17.4s}, [x5], #32\n"
    "ld1 {v20.4s, v21.4s}, [x6], #32\n"
    "ld1 {v24.4s, v25.4s}, [x7], #32\n"
    "ld1 {v28.4s, v29.4s}, [%[weight]], #32\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v2.4s, v20.4s, v28.4s\n"
    "fmla v3.4s, v24.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v1.4s, v17.4s, v29.4s\n"
    "fmla v2.4s, v21.4s, v29.4s\n"
    "fmla v3.4s, v25.4s, v29.4s\n"
    "sub %[deep], %[deep], #8\n"
    "b 7f\n"
    "4:\n"  // LoopD4
    "cmp %[deep], #4\n"
    "blt 7f\n"
    "ld1 {v4.4s}, [%[input]], #16\n"
    "ld1 {v16.4s}, [x5], #16\n"
    "ld1 {v20.4s}, [x6], #16\n"
    "ld1 {v24.4s}, [x7], #16\n"
    "ld1 {v28.4s}, [%[weight]], #16\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v2.4s, v20.4s, v28.4s\n"
    "fmla v3.4s, v24.4s, v28.4s\n"
    "sub %[deep], %[deep], #4\n"
    "7:\n"
    "cbz %[deep], 6f\n"
    "dup v4.2d, xzr\n"
    "dup v16.2d, xzr\n"
    "dup v20.2d, xzr\n"
    "dup v24.2d, xzr\n"
    "dup v28.2d, xzr\n"
    "subs %[deep], %[deep], #2\n"
    "blt 5f\n"
    "ld1 {v4.d}[0], [%[input]], #8\n"  // LoopD2
    "ld1 {v16.d}[0], [x5], #8\n"
    "ld1 {v20.d}[0], [x6], #8\n"
    "ld1 {v24.d}[0], [x7], #8\n"
    "ld1 {v28.d}[0], [%[weight]], #8\n"
    "cbz %[deep], 8f\n"
    "5:\n"  // LoopD1
    "ld1 {v4.s}[3], [%[input]]\n"
    "ld1 {v16.s}[3], [x5]\n"
    "ld1 {v20.s}[3], [x6]\n"
    "ld1 {v24.s}[3], [x7]\n"
    "ld1 {v28.s}[3], [%[weight]]\n"
    "8:\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v2.4s, v20.4s, v28.4s\n"
    "fmla v3.4s, v24.4s, v28.4s\n"
    "6:\n"
    "trn1 v4.4s, v0.4s, v2.4s\n"
    "trn2 v5.4s, v0.4s, v2.4s\n"
    "trn1 v6.4s, v1.4s, v3.4s\n"
    "trn2 v7.4s, v1.4s, v3.4s\n"
    "zip1 v0.4s, v4.4s, v6.4s\n"
    "zip1 v1.4s, v5.4s, v7.4s\n"
    "zip2 v2.4s, v4.4s, v6.4s\n"
    "zip2 v3.4s, v5.4s, v7.4s\n"
    "fadd v4.4s, v0.4s, v1.4s\n"
    "fadd v5.4s, v2.4s, v3.4s\n"
    "fadd v0.4s, v4.4s, v5.4s\n"
    "cbz %[bias], 9f\n"
    "ld1r {v1.4s}, [%[bias]]\n"
    "fadd v0.4s, v0.4s, v1.4s\n"
    "9:\n"
    "st1 {v0.4s}, [%[output]]\n"

    :
    : [input] "r"(input), [weight] "r"(weight), [output] "r"(output), [bias] "r"(bias), [deep] "r"(deep)
    : "x5", "x6", "x7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
      "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

void MatMul2x1Kernel(const float *input, const float *weight, const float *output, const float *bias, size_t deep) {
  // 1: LoopD16, 2: LoopD12, 3: LoopD8, 4: LoopD4, 5: LoopD1, 6: LoopDEnd, 7: LoopDTail, 8: LoopDTailCompute
  // 9: WriteBack
  asm volatile(
    "add x5, %[input], %[deep], LSL #2\n"
    "dup v0.2d, xzr\n"
    "dup v1.2d, xzr\n"
    "subs %[deep], %[deep], #16\n"
    "blt 2f\n"
    "1:\n"  // LoopD16
    "ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [%[input]], #64\n"
    "ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x5], #64\n"
    "ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [%[weight]], #64\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v1.4s, v17.4s, v29.4s\n"
    "fmla v0.4s, v6.4s, v30.4s\n"
    "fmla v1.4s, v18.4s, v30.4s\n"
    "fmla v0.4s, v7.4s, v31.4s\n"
    "fmla v1.4s, v19.4s, v31.4s\n"
    "subs %[deep], %[deep], #16\n"
    "bge 1b\n"
    "2:\n"  // LoopD12
    "adds %[deep], %[deep], #16\n"
    "cbz %[deep], 6f\n"
    "cmp %[deep], #12\n"
    "blt 3f\n"
    "ld1 {v4.4s, v5.4s, v6.4s}, [%[input]], #48\n"
    "ld1 {v16.4s, v17.4s, v18.4s}, [x5], #48\n"
    "ld1 {v28.4s, v29.4s, v30.4s}, [%[weight]], #48\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v1.4s, v17.4s, v29.4s\n"
    "fmla v0.4s, v6.4s, v30.4s\n"
    "fmla v1.4s, v18.4s, v30.4s\n"
    "sub %[deep], %[deep], #12\n"
    "b 7f\n"
    "3:\n"  // LoopD8
    "cmp %[deep], #8\n"
    "blt 4f\n"
    "ld1 {v4.4s, v5.4s}, [%[input]], #32\n"
    "ld1 {v16.4s, v17.4s}, [x5], #32\n"
    "ld1 {v28.4s, v29.4s}, [%[weight]], #32\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v1.4s, v17.4s, v29.4s\n"
    "sub %[deep], %[deep], #8\n"
    "b 7f\n"
    "4:\n"  // LoopD4
    "cmp %[deep], #4\n"
    "blt 7f\n"
    "ld1 {v4.4s}, [%[input]], #16\n"
    "ld1 {v16.4s}, [x5], #16\n"
    "ld1 {v28.4s}, [%[weight]], #16\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "sub %[deep], %[deep], #4\n"
    "7:\n"
    "cbz %[deep], 6f\n"
    "subs %[deep], %[deep], #2\n"
    "blt 5f\n"
    "ld1 {v4.d}[0], [%[input]], #8\n"  // LoopD2
    "ld1 {v16.d}[0], [x5], #8\n"
    "ld1 {v28.d}[0], [%[weight]], #8\n"
    "cbz %[deep], 8f\n"
    "5:\n"  // LoopD1
    "ld1 {v4.s}[3], [%[input]]\n"
    "ld1 {v16.s}[3], [x5]\n"
    "ld1 {v28.s}[3], [%[weight]]\n"
    "8:\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v1.4s, v16.4s, v28.4s\n"
    "6:\n"
    "st1 {v0.4s, v1.4s}, [%[output]]\n"

    :
    : [input] "r"(input), [weight] "r"(weight), [output] "r"(output), [bias] "r"(bias), [deep] "r"(deep)
    : "x5", "v0", "v1", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v28", "v29", "v30", "v31");
}

void MatMul1x1Kernel(const float *input, const float *weight, const float *output, const float *bias, size_t deep) {
  // 1: LoopD16, 2: LoopD12, 3: LoopD8, 4: LoopD4, 5: LoopD1, 6: LoopDEnd, 7: LoopDTail, 8: LoopDTailCompute
  // 9: WriteBack
  asm volatile(
    "dup v0.2d, xzr\n"
    "subs %[deep], %[deep], #16\n"
    "blt 2f\n"
    "1:\n"  // LoopD16
    "ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [%[input]], #64\n"
    "ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [%[weight]], #64\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v0.4s, v6.4s, v30.4s\n"
    "fmla v0.4s, v7.4s, v31.4s\n"
    "subs %[deep], %[deep], #16\n"
    "bge 1b\n"
    "2:\n"  // LoopD12
    "adds %[deep], %[deep], #16\n"
    "cbz %[deep], 6f\n"
    "cmp %[deep], #12\n"
    "blt 3f\n"
    "ld1 {v4.4s, v5.4s, v6.4s}, [%[input]], #48\n"
    "ld1 {v28.4s, v29.4s, v30.4s}, [%[weight]], #48\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "fmla v0.4s, v6.4s, v30.4s\n"
    "sub %[deep], %[deep], #12\n"
    "b 7f\n"
    "3:\n"  // LoopD8
    "cmp %[deep], #8\n"
    "blt 4f\n"
    "ld1 {v4.4s, v5.4s}, [%[input]], #32\n"
    "ld1 {v28.4s, v29.4s}, [%[weight]], #32\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "fmla v0.4s, v5.4s, v29.4s\n"
    "sub %[deep], %[deep], #8\n"
    "b 7f\n"
    "4:\n"  // LoopD4
    "cmp %[deep], #4\n"
    "blt 7f\n"
    "ld1 {v4.4s}, [%[input]], #16\n"
    "ld1 {v28.4s}, [%[weight]], #16\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "sub %[deep], %[deep], #4\n"
    "7:\n"
    "cbz %[deep], 6f\n"
    "subs %[deep], %[deep], #2\n"
    "blt 5f\n"
    "ld1 {v4.d}[0], [%[input]], #8\n"  // LoopD2
    "ld1 {v28.d}[0], [%[weight]], #8\n"
    "cbz %[deep], 8f\n"
    "5:\n"  // LoopD1
    "ld1 {v4.s}[3], [%[input]]\n"
    "ld1 {v28.s}[3], [%[weight]]\n"
    "8:\n"
    "fmla v0.4s, v4.4s, v28.4s\n"
    "6:\n"
    "st1 {v0.4s}, [%[output]]\n"

    :
    : [input] "r"(input), [weight] "r"(weight), [output] "r"(output), [bias] "r"(bias), [deep] "r"(deep)
    : "v0", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v28", "v29", "v30", "v31");
}

void GemmIsNotPackByRow(const float *a, const float *b, float *c, const float *bias, int m, int k) {
  // gemm dot is [m, k] * [k, 1] ==>> [m, 1]
  int m_index = 0;
  int m_block = m / C4NUM * C4NUM;
  float *output = c;
  float *input = (float *)a;
  int step = k * C4NUM;
  float bias_data = 0;
  if (bias != NULL) {
    bias_data = *bias;
  }
  for (; m_index < m_block; m_index += C4NUM) {
    MatMul4x1Kernel(input, b, output, bias, k);
    input += step;
    output += C4NUM;
  }
  float tmp[8] = {0};
  int remain = m - m_index;
  if (remain & 0x2) {
    MatMul2x1Kernel(input, b, tmp, bias, k);
    input += k * C2NUM;
    output[0] = tmp[0] + tmp[1] + tmp[2] + tmp[3] + bias_data;
    output[1] = tmp[4] + tmp[5] + tmp[6] + tmp[7] + bias_data;
    output += C2NUM;
  }
  if (remain & 0x1) {
    MatMul1x1Kernel(input, b, tmp, bias, k);
    output[0] = tmp[0] + tmp[1] + tmp[2] + tmp[3] + bias_data;
  }
}
#endif