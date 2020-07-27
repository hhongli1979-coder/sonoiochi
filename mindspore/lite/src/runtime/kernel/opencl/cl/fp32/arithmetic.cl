__kernel void ArithmeticAdd(__global float *input_a,
                            __global float *input_b,
                            __global float *output,
                            const unsigned int n) {
    int id = get_global_id(0);
    if (id < n) {
        output[id] = input_a[id] + input_b[id];
    }
}
__kernel void ArithmeticSub(__global float *input_a,
                            __global float *input_b,
                            __global float *output,
                            const unsigned int n) {
    int id = get_global_id(0);
    if (id < n) {
        output[id] = input_a[id] - input_b[id];
    }
}
__kernel void ArithmeticMul(__global float *input_a,
                            __global float *input_b,
                            __global float *output,
                            const unsigned int n) {
    int id = get_global_id(0);
    if (id < n) {
        output[id] = input_a[id] * input_b[id];
    }
}
__kernel void ArithmeticDiv(__global float *input_a,
                            __global float *input_b,
                            __global float *output,
                            const unsigned int n) {
    int id = get_global_id(0);
    if (id < n) {
        output[id] = input_a[id] * input_b[id];
    }
}

__kernel void ArithmeticBiasAdd(__global float *input,
                                __global float *output,
                                const float weight,
                                const float bias,
                                const unsigned int n) {
    int id = get_global_id(0);
    if (id < n) {
        output[id] = weight * input[id] + bias;
    }
}
