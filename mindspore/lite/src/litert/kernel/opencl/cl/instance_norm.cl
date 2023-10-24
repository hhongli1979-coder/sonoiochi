#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__constant sampler_t smp_none = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define C4NUM 4

__kernel void ComputeMeanVarHW(__read_only image2d_t src_data, __global FLT *mean_, __global FLT *var_,
                               int4 in_shape) {
  // in_shape[n, h, w, c/4]
  int X = get_global_id(0);  // c/4
  if (X >= in_shape.w) {
    return;
  }
  // compute mean
  float4 mean_temp = (float4)(0.f);
  for (int h = 0; h < in_shape.y; h++) {
    for (int w = 0; w < in_shape.z; w++) {
      mean_temp += convert_float4(READ_IMAGE(src_data, smp_none, (int2)(w * in_shape.w + X, h)));
    }
  }
  mean_temp /= in_shape.y * in_shape.z;
  mean_[X * C4NUM] = TO_FLT(mean_temp.x);
  mean_[X * C4NUM + 1] = TO_FLT(mean_temp.y);
  mean_[X * C4NUM + 2] = TO_FLT(mean_temp.z);
  mean_[X * C4NUM + 3] = TO_FLT(mean_temp.w);

  // compute var
  float4 var_temp = (float4)(0.f);
  for (int h = 0; h < in_shape.y; h++) {
    for (int w = 0; w < in_shape.z; w++) {
      FLT4 var_temp_ = READ_IMAGE(src_data, smp_none, (int2)(w * in_shape.w + X, h));
      var_temp_ -= TO_FLT4(mean_temp);
      var_temp += convert_float4(var_temp_ * var_temp_);
    }
  }
  var_temp /= in_shape.y * in_shape.z;
  var_[X * C4NUM] = TO_FLT(var_temp.x);
  var_[X * C4NUM + 1] = TO_FLT(var_temp.y);
  var_[X * C4NUM + 2] = TO_FLT(var_temp.z);
  var_[X * C4NUM + 3] = TO_FLT(var_temp.w);
}

__kernel void InstanceNorm_NHWC4(__read_only image2d_t src_data, __write_only image2d_t dst_data,
                                 __global FLT *mean_, __global FLT *variance_, __global FLT *gamma_,
                                 __global FLT *beta_, int4 in_shape, float epsilon_, int unalign_input_w) {
  // in_shape (n, h, w, c/4)
  int X = get_global_id(0);  // h
  int Y = get_global_id(1);  // w
  int Z = get_global_id(2);  // c/4
  if (X >= in_shape.y || Y >= in_shape.z || Z >= in_shape.w) {
    return;
  }
  FLT4 result = READ_IMAGE(src_data, smp_none, (int2)((Y) * in_shape.w + Z, (X)));
  FLT result_mean[4] = {0.f, 0.f, 0.f, 0.f};
  FLT result_var[4] = {0.f, 0.f, 0.f, 0.f};
  FLT result_scale[4] = {0.f, 0.f, 0.f, 0.f};
  FLT result_offset[4] = {0.f, 0.f, 0.f, 0.f};
  if ((Z + 1) * C4NUM <= unalign_input_w) {
    for (int i = 0; i < C4NUM; ++i) {
      result_mean[i] = mean_[Z * C4NUM + i];
      result_var[i] = variance_[Z * C4NUM + i];
      result_scale[i] = gamma_[Z * C4NUM + i];
      result_offset[i] = beta_[Z * C4NUM + i];
    }
  } else {
    for (int i = 0; i < unalign_input_w % C4NUM; ++i) {
      result_mean[i] = mean_[Z * C4NUM + i];
      result_var[i] = variance_[Z * C4NUM + i];
      result_scale[i] = gamma_[Z * C4NUM + i];
      result_offset[i] = beta_[Z * C4NUM + i];
    }
  }
  result.x = result_scale[0] * ((result.x - result_mean[0]) / sqrt(result_var[0] + epsilon_)) + result_offset[0];
  result.y = result_scale[1] * ((result.y - result_mean[1]) / sqrt(result_var[1] + epsilon_)) + result_offset[1];
  result.z = result_scale[2] * ((result.z - result_mean[2]) / sqrt(result_var[2] + epsilon_)) + result_offset[2];
  result.w = result_scale[3] * ((result.w - result_mean[3]) / sqrt(result_var[3] + epsilon_)) + result_offset[3];
  WRITE_IMAGE(dst_data, (int2)((Y) * in_shape.w + Z, (X)), result);
}
