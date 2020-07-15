// padding is SAME: boutput_wh = ceil(input_wh / strides_wh)
// padding is VALID: output_wh = ceil((input_wh - (kernel_wh - 1) * dilation_wh) / strides_wh)

__kernel void MaxPooling2d(__read_only float4* input,
                            __write_only float4* output,
                             int4 input_size,
                             int4 output_size,
                             int2 stride,
                             int2 kernel_size,
                             int2 padding,
                            ) {
  // axis to dst tensor coordinate
  int dst_width = get_global_id(0);
  int dst_height = get_global_id(1);
  int dst_channel = get_global_id(2);

  // boundary check
  if (dst_width >= output_size.x || dst_height >= output_size.y || dst_channel >= output_size.z) {
    return;
  }

  float4 maximum = (float4)(-10000.0f);
  int xs = dst_width * stride.x + padding.x;
  int ys = dst_height * stride.y + padding.y;

  for (int ky = 0; ky < kernel_size.y; ++ky) {
    int y_c = ys + ky;
    if (y_c < 0 || y_c >= input_size.y) {
      continue;
    }
    for (int kx = 0; kx < kernel_size.x; ++kx) {
      int x_c = xs + kx;
      if (x_c < 0 || x_c >= input_size.x) {
        continue;
      }
      float4 src = input[(((dst_channel) * input_size.y + (y_c)) * input_size.x + (x_c))];
      maximum = max(src, maximum);
    }
  }
  output[(((dst_channel) * output_size.y + (dst_height)) * output_size.x + (dst_width))] = maximum;
}