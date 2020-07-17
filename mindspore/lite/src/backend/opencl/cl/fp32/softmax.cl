__kernel void SoftMax(__read_only image2d_t input,
                      __write_only image2d_t output,
                      int4 input_size) {
  int X = get_global_id(0);
  int Y = get_global_id(1);

  if (X >= input_size.x || Y >= input_size.y) {
    return;
  }

  float sum = 0.0f;
  for (int d = 0; d < input_size.w; ++d) {
    float4 t = read_imagef(input, (int2)((X), (Y) * 4 + (d)));
    sum += exp(t.x);
    if (d * 4 + 1 < input_size.z) sum += exp(t.y);
    if (d * 4 + 2 < input_size.z) sum += exp(t.z);
    if (d * 4 + 3 < input_size.z) sum += exp(t.w);
  }

  for (int d = 0; d < input_size.w; ++d) {
    float4 t = read_imagef(input, (int2)((X), (Y) * 4 + (d)));
    t = exp(t) / sum;
    float4 result = convert_float4(t);
    write_imagef(output, (int2)((X), (Y) * 4 + (d)), result);
  }
}