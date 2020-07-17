#define CI_TILE 4
#define CO_TILE 4

#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))

//#pragma OPENCL EXTENSION cl_arm_printf : enable
__kernel void convolution(__global float *input,
                          __global float *weight,
                          __global float *bias,
                          __global float *output,
                          const int4 input_shape,  // NHWC
                          const int4 weight_shape, // OHWI
                          const int4 output_shape, // NHWC
                          const int2 stride,       // HW
                          const int4 pad)          // top bottom left right
{
    int ow = get_global_id(0);
    int oh = get_global_id(1);
    int co_outer = get_global_id(2);

    // TODO: support N>1
    // int N = input_shape.x;
    int CI = input_shape.w, IH = input_shape.y, IW = input_shape.z;
    int CO = output_shape.w, OH = output_shape.y, OW = output_shape.z;
    int KH = weight_shape.y, KW = weight_shape.z;
    int stride_h = stride.x, stride_w = stride.y;
    int pad_top = pad.x, pad_bottom = pad.y, pad_left = pad.z, pad_right = pad.w;
    int CI_TILED_NUM = UP_DIV(CI, CI_TILE);

    float4 r000 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (int kh = 0; kh < KH; ++kh)
    {
        int ih = kh + oh * stride_h - pad_top;
        for (int kw = 0; kw < KW; ++kw)
        {
            int iw = kw + ow * stride_w - pad_left;
            for (int ci_outter = 0; ci_outter < CI_TILED_NUM; ++ci_outter)
            {
                for (int ci_inner = 0; ci_inner < CI_TILE; ++ci_inner)
                {
                    int ci = ci_outter * CI_TILE + ci_inner;
                    if (ci >= CI)
                        break;

                    int input_idx = ih * IW * CI + iw * CI + ci;
                    float value = 0;
                    if (ih < 0 || ih >= IH || iw < 0 || iw >= IW)
                        value = 0;
                    else
                        value = input[input_idx];

                    int CO_TILE_OFFSET = KH * KW * CI;
                    int weight_idx = (co_outer * CO_TILE) * CO_TILE_OFFSET +
                                     kh * KW * CI +
                                     kw * CI +
                                     ci;
                    r000.x += weight[weight_idx + 0 * CO_TILE_OFFSET] * value;
                    r000.y += weight[weight_idx + 1 * CO_TILE_OFFSET] * value;
                    r000.z += weight[weight_idx + 2 * CO_TILE_OFFSET] * value;
                    r000.w += weight[weight_idx + 3 * CO_TILE_OFFSET] * value;
                }
            }
        }
    }
    int output_idx = oh * OW * CO + ow * CO + (co_outer * CO_TILE);
    output[output_idx + 0] = r000.x + bias[co_outer * CO_TILE + 0];
    output[output_idx + 1] = r000.y + bias[co_outer * CO_TILE + 1];
    output[output_idx + 2] = r000.z + bias[co_outer * CO_TILE + 2];
    output[output_idx + 3] = r000.w + bias[co_outer * CO_TILE + 3];
}