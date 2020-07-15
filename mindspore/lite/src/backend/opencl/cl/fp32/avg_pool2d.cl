// padding is SAME: boutput_wh = ceil(input_wh / strides_wh)
// padding is VALID: output_wh = ceil((input_wh - (kernel_wh - 1) * dilation_wh) / strides_wh)

__kernel void max_pooling2d(__read_only float4* input,
                            __write_only float4* output,
                            __private const int4 input_size,
                            __private const int4 output_size,
                            __private const int2 stride,
                            __private const int2 kernel_size,
                            __private const int2 padding,
                            ) {
  // axis to dst tensor coordinate
  int dst_width = get_global_id(0);
  int dst_height = get_global_id(1);
  int dst_channel = get_global_id(2);

  // boundary check
  if (dst_width >= output_size.x || dst_height >= output_size.y || dst_channel >= output_size.z) {
    return;
  }

  float4 r = (float4)(0.0f);
  float window_size = 0.0;
  int xs = dst_width * stride.x + padding.x;
  int ys = dst_height * stride.y + padding.y;

  for (int ky = 0; ky < kernel_size.y; ++ky) {
    int y_c = ys + ky;
    bool outside_y = y_c < 0 || y_c >= input_size.y;
    for (int kx = 0; kx < kernel_size.x; ++kx) {
      int x_c = xs + kx;
      bool outside = outside_y || x_c < 0 || x_c >= input_size.x;
      r += !outside ? input[(((dst_channel) * input_size.y + (y_c)) * input_size.x + (x_c))] : (float4)(0.0f);
      window_size += !outside ? 1.0 : 0.0;
    }
  }
  FLT4 result = convert_float4(r / window_size);
  output[(((dst_channel) * output_size.y + (dst_height)) * output_size.x + (dst_width))] = result;
}