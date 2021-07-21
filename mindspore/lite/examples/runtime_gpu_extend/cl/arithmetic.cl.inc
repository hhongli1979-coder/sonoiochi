static const char *arithmetic_source ="\n" 
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" \
"__constant sampler_t smp_none = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;\n" \
"\n" \
"__kernel void ElementAdd(__read_only image2d_t input_a, __read_only image2d_t input_b, __write_only image2d_t output,\n" \
"                         const int2 output_shape) {\n" \
"  int X = get_global_id(0);\n" \
"  int Y = get_global_id(1);\n" \
"  if (X >= output_shape.x || Y >= output_shape.y) {\n" \
"    return;\n" \
"  }\n" \
"\n" \
"  FLT4 a = READ_IMAGE(input_a, smp_none, (int2)(X, Y));\n" \
"  FLT4 b = READ_IMAGE(input_b, smp_none, (int2)(X, Y));\n" \
"  FLT4 result = a + b;\n" \
"\n" \
"  WRITE_IMAGE(output, (int2)(X, Y), result);\n" \
"}\n" \
;
