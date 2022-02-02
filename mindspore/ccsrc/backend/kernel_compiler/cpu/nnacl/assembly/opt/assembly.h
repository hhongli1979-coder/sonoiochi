//
// Created by yeyunpeng on 2022/1/30.
//

#ifndef LITE_ASSEMBLY_H
#define LITE_ASSEMBLY_H
extern "C" {
void MatMulAssembly(const int8_t *a, const int8_t *b, float *out, size_t r4div, size_t c16div, size_t deep4,
                    float *multi_scales, float *bias);
};
#endif  // LITE_ASSEMBLY_H
