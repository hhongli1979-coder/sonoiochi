#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define FLT half
#define FLT4 half4
#define FLT16 half16
__kernel void conv2d_transpose2x2(__global FLT4 *inputx, __global FLT16 *weight, __global FLT4 *bias,
                                  __global FLT4 *output, int2 kernel_size, int2 stride, int2 padding, int4 src_size,
                                  int4 dst_size) {
  int h = get_global_id(0);
  int w = get_global_id(1);
  int co = get_global_id(2);
  // pad = 0
  if ((h - padding.x) * 2 >= dst_size.x || (w - padding.y) * 2 >= dst_size.y || co >= dst_size.z) return;
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      int src_h = h + i - padding.x;
      int str_w = w + j - padding.y;
      if (src_h < 0 || src_h >= src_size.x || str_w < 0 || str_w >= src_size.y) continue;
      int src_base = (src_h * src_size.y + str_w) * src_size.z;
      FLT4 result = (FLT4)(0.f);
      for (int ci_i = 0; ci_i < src_size.z; ci_i += 1) {
        // N H W CI 4
        FLT4 x = inputx[src_base + ci_i];
        // CO KH KW CI 4 4
        FLT16 w_flt16 = weight[((co * kernel_size.x + i) * kernel_size.y + j) * src_size.z + ci_i];
        result += x.x * w_flt16.s0123;
        result += x.y * w_flt16.s4567;
        result += x.z * w_flt16.s89ab;
        result += x.w * w_flt16.scdef;
      }
      result += bias[co];
      // N H W CO 4
      int dst_h = 2 * h + i - padding.x;
      int dst_w = 2 * w + j - padding.y;
      output[(dst_h * dst_size.y + dst_w) * dst_size.z + co] = result;
    }
  }
}