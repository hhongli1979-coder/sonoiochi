#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define FLT4 float4
#define FLT16 float16
__kernel void MatMul(__global FLT4 *x, __global FLT16 *weight,
                        __global FLT4 *buffer, int2 offset_ci,
                        int2 offset_co) {
  int2 gid = (int2)(get_global_id(0), get_global_id(1));
  int2 lid = (int2)(get_local_id(0), get_local_id(1));
  FLT4 s = (FLT4)(0.0f);
  bool inside = gid.x < offset_co.y;
  for (uint i = lid.y; i < offset_ci.y && inside; i += 4) {
    FLT4 v = x[i];
    FLT16 w = weight[gid.x + i * offset_co.y];
    s.x += dot(v, w.s0123);
    s.y += dot(v, w.s4567);
    s.z += dot(v, w.s89ab);
    s.w += dot(v, w.scdef);
  }
  __local FLT4 temp[64][4];
  temp[lid.x][lid.y] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid.y == 0 && inside) {
    s += temp[lid.x][1];
    s += temp[lid.x][2];
    s += temp[lid.x][3];
    buffer[gid.x] = s;
    // memory pollution? or protected by opencl
  }
}


 // can optimize with 4x4 output one time.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void matmul_v2(__global float4 *x, __global float16 *weight,
                        __global float4 *buffer, int2 offset_n, int2 offset_ci,
                        int2 offset_co) {
  int2 gid = (int2)(get_global_id(0), get_global_id(1));
  int2 lid = (int2)(get_local_id(0), get_local_id(1));
  float4 s = (float4)(0.0f);
  __global float *x_offset_start = (__global float *)x;
  x_offset_start += gid.x * offset_ci.x;
  bool inside = gid.x < offset_n.x;
  for (uint i = lid.y; i < offset_ci.y && inside; i += 4) {
    float4 v = ((__global float4 *)(x_offset_start))[i];
    float16 w = weight[gid.y / 4 + i * offset_co.y];
    s.x += dot(v, w.s0123);
    s.y += dot(v, w.s4567);
    s.z += dot(v, w.s89ab);
    s.w += dot(v, w.scdef);
  }
  __local float4 temp[64][4];
  temp[lid.x][lid.y] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid.y == 0 && inside) {
    s += temp[lid.x][1];
    s += temp[lid.x][2];
    s += temp[lid.x][3];
    __global float *out_offset = (__global float *)(buffer);
    out_offset += gid.x * offset_co.x;
    int inside_co = offset_co.x - gid.y;
    if (inside_co >= 4) {
      ((__global float4 *)(out_offset))[gid.y / 4] = s;
    } else {
      if (inside_co >= 3) {
        out_offset[gid.y + 2] = s.z;
      }
      if (inside_co >= 2) {
        out_offset[gid.y + 1] = s.y;
      }
      if (inside_co >= 1) {
        out_offset[gid.y] = s.x;
      }
    }
  }
}