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

__kernel void ArithmeticBiasAdd(__global float4 *input,
                                __global float4 *output,
                                const float4 weight_sparse,
                                const float4 bias_sparse,
                                const unsigned int n,
                                const unsigned int C,
                                const unsigned int c) {
    const int local_size = get_local_size(0);
    const int local_idx = get_local_id(0);
    const int c_offset = c != 0 ? 1 : 0;
    const int group_offset =  get_group_id(0) * local_size * (C + c_offset);
    const float4 weight_vec = (float4)(weight_sparse.x);
    const float4 bias_vec = (float4)(bias_sparse.x);

    for (int i = 0; i < C + c_offset; i++) {
        int offset =  group_offset + i * local_size + local_idx;
        if (offset < n * (C + c_offset)) {
            float4 weight = offset % (C + c_offset) == 0 ? weight_sparse : weight_vec;
            float4 bias   = offset % (C + c_offset) == 0 ? bias_sparse : bias_vec;
            output[offset] = weight * input[offset] + bias;
        }
    }
}
