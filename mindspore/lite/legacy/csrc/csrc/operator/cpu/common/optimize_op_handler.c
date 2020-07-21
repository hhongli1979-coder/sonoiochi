#include <stdlib.h>

extern void MSGemmint8to32_8x4_Uinit_optimized(int32_t* dst, const int8_t* src, const int8_t* weight,
                                               size_t src_depth_quad, size_t dst_step, size_t dst_depth_qua,
                                               const int32_t* inputSummerd);

void MSGemmint8to32_8x4_Uinit_optimized_handler(int32_t* dst, const int8_t* src, const int8_t* weight,
                                                size_t src_depth_quad, size_t dst_step, size_t dst_depth_qua,
                                                const int32_t* inputSummerd) {
  return MSGemmint8to32_8x4_Uinit_optimized(dst, src, weight, src_depth_quad, dst_step, dst_depth_qua, inputSummerd);
}