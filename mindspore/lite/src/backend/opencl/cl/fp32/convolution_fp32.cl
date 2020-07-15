#define CI_TILE 4
#define CO_TILE 4

int DivideRoundUp(int n, int div)
{
    int q = n / div;
    return n % div == 0 ? q : q + 1;
}

//#pragma OPENCL EXTENSION cl_arm_printf : enable
__kernel void conv(__global float *input,
                   __global float *weight,
                   __global float *output,
                   const int4 input_shape,
                   const int4 weight_shape,
                   const int4 output_shape,
                   const int2 stride,
                   const int4 pad)
{
    int N = input_shape.x;
    int CI = input_shape.y;
    int IH = input_shape.z;
    int IW = input_shape.w;

    int CO = weight_shape.x;
    int KH = weight_shape.z;
    int KW = weight_shape.w;

    int OH = output_shape.z;
    int OW = output_shape.w;

    int strideH = stride.x;
    int strideW = stride.y;

    int padTop = pad.x;
    int padBottom = pad.y;
    int padLeft = pad.z;
    int padRight = pad.w;


    int w = get_global_id(0);
    int h = get_global_id(1);
    int co_outer = get_global_id(2);

    float4 r000 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (int kh = 0; kh < KH; ++kh)
    {
        int y = kh + h * strideH - padTop;
        for (int kw = 0; kw < KW; ++kw)
        {
            int x = kw + w * strideW - padLeft;
            for (int ci_outter = 0; ci_outter < DivideRoundUp(CI, CI_TILE); ++ci_outter)
            {
                for (int ci_inner = 0; ci_inner < CI_TILE; ++ci_inner)
                {
                    int ci = ci_outter * CI_TILE + ci_inner;
                    if (ci >= CI)
                        break;

                    int input_idx = ci * IH * IW + y * IW + x;
                    float value;
                    if (y < 0 || y >= IH || x < 0 || x >= IW)
                        value = 0;
                    else
                        value = input[input_idx];

                    int OFFSET = CI * KH * KW;
                    int weight_idx = co_outer * CO_TILE * OFFSET +
                                     (ci_outter * CO_TILE + ci_inner) * KH * KW +
                                     kh * KW + kw;
                    r000.x += weight[weight_idx + 0 * OFFSET] * value;
                    r000.y += weight[weight_idx + 1 * OFFSET] * value;
                    r000.z += weight[weight_idx + 2 * OFFSET] * value;
                    r000.w += weight[weight_idx + 3 * OFFSET] * value;
                }
            }
        }
    }
    int output_idx = co_outer * CO_TILE * OH * OW + h * OW + w;
    output[output_idx + 0 * OH * OW] = r000.x;
    output[output_idx + 1 * OH * OW] = r000.y;
    output[output_idx + 2 * OH * OW] = r000.z;
    output[output_idx + 3 * OH * OW] = r000.w;
}