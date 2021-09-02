#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void Shape(const int4 input, __write_only imaged2d_t output) {
    WRITE_IMAGE(output, (int2)(0, 0), input);
}
