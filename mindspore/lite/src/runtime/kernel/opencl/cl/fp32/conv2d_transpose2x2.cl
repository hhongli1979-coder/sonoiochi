#define FLT float
#define FLT4 float4
#define FLT16 float16
__constant sampler_t smp_zero = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
__kernel void conv2d_transpose2x2(__read_only image2d_t src_data, __global FLT16 *weight, __read_only image2d_t biases,
                                  __write_only image2d_t dst_data, int2 kernel_size, int2 stride, int2 padding,
                                  int4 src_size, int4 dst_size) {
  int h = get_global_id(0);
  int kh = h % 2;
  int src_h = h / 2;
  src_h = src_h * 2;
  int w = get_global_id(1);
  int kw = w % 2;
  int src_w = w / 2;
  src_w = src_w * 2;
  int co = get_global_id(2);
  if (h * 2 >= dst_size.x || w * 2 >= dst_size.y || co >= dst_size.z) return;
  FLT4 r0 = (FLT4)(0.f);
  FLT4 r1 = (FLT4)(0.f);
  FLT4 r2 = (FLT4)(0.f);
  FLT4 r3 = (FLT4)(0.f);
  int base_w = (co * 4 + kh + kw * 2) * src_size.z;
  for (int ci = 0; ci < src_size.z; ++ci) {
    FLT4 x0 = read_imagef(src_data, smp_zero, (int2)(src_h, (src_w)*src_size.z + ci));
    FLT4 x1 = read_imagef(src_data, smp_zero, (int2)(src_h + 1, (src_w)*src_size.z + ci));
    FLT4 x2 = read_imagef(src_data, smp_zero, (int2)(src_h, (src_w + 1) * src_size.z + ci));
    FLT4 x3 = read_imagef(src_data, smp_zero, (int2)(src_h + 1, (src_w + 1) * src_size.z + ci));
    FLT16 w = weight[base_w++];
    r0 += x0.x * w.s0123;
    r0 += x0.y * w.s4567;
    r0 += x0.z * w.s89ab;
    r0 += x0.w * w.scdef;

    r1 += x1.x * w.s0123;
    r1 += x1.y * w.s4567;
    r1 += x1.z * w.s89ab;
    r1 += x1.w * w.scdef;

    r2 += x2.x * w.s0123;
    r2 += x2.y * w.s4567;
    r2 += x2.z * w.s89ab;
    r2 += x2.w * w.scdef;

    r3 += x3.x * w.s0123;
    r3 += x3.y * w.s4567;
    r3 += x3.z * w.s89ab;
    r3 += x3.w * w.scdef;
  }
  FLT4 bias_val = read_imagef(biases, smp_zero, (int2)(co, 0));
  r0 += bias_val;
  r1 += bias_val;
  r2 += bias_val;
  r3 += bias_val;

  write_imagef(dst_data, (int2)(2 * src_h + kh, (2 * src_w + kw) * dst_size.z + co), r0);
  write_imagef(dst_data, (int2)(2 * src_h + kh + 2, (2 * src_w + kw) * dst_size.z + co), r1);
  write_imagef(dst_data, (int2)(2 * src_h + kh, (2 * src_w + kw + 2) * dst_size.z + co), r2);
  write_imagef(dst_data, (int2)(2 * src_h + kh + 2, (2 * src_w + kw + 2) * dst_size.z + co), r3);
}