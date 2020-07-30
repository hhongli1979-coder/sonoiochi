

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_GEMM_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_GEMM_H_

void gemm(int transpose_a, int transpose_b, int M, int N, int K, float alpha,
        float *mat_a, int lda,
        float *mat_b, int ldb,
        float beta,
        float *mat_c, int ldc);

#endif //MINDSPORE_LITE_SRC_BACKEND_ARM_GEMM_H_