/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "resize_bicubic_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T, typename S>
__global__ void ResizeBicubic(const T *input, const int n, const int c, const int input_h, const int input_w,
  const int output_h, const int output_w, const int nhwc, const int hwc, const int wc, const S h_scale,
  const S w_scale, bool half_pixel_centers,S *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < nhwc;pos += gridDim.x * blockDim.x) {
    
    int posn = pos / hwc;
    int posc = pos % c;
    int posh = pos / wc % output_h;
    int posw = pos /c % output_w;
    S posw_scaled=0;
    S posh_scaled=0;
    S A= -0.75;
    if(input_h == output_h && input_w ==output_w){
      S val =input[pos];
      output[pos]= val;
      return ;
    }
    if(half_pixel_centers){
      posw_scaled=(static_cast<S>(posw)+static_cast<S>(0.5))*w_scale-static_cast<S>(0.5);
      posh_scaled=(static_cast<S>(posh)+static_cast<S>(0.5))*h_scale-static_cast<S>(0.5);
      A = -0.5;}
    else {
      posw_scaled = w_scale * posw;
      posh_scaled = h_scale * posh;
    }
    const int w_low = static_cast<int>(floorf(posw_scaled)) > 0 ? static_cast<int>(floorf(posw_scaled)) : 0; // NOLINT
    const int w_high = static_cast<int>(ceilf(posw_scaled)) < input_w - 1 ?static_cast<int>(ceilf(posw_scaled)):input_w -1; // NOLINT
    const int h_low = static_cast<int>(floorf(posh_scaled)) > 0 ? static_cast<int>(floorf(posh_scaled)) : 0; // NOLINT
    const int h_high = static_cast<int>(ceilf(posh_scaled)) < input_h - 1 ? static_cast<int>(ceilf(posh_scaled)) : input_h - 1; // NOLINT
    const S w_alpha = posw_scaled - w_low;
    const S h_alpha = posh_scaled - h_low;
    S coefficients[4];
    S coeffs0,coeffs1,coeffs2,coeffs3;
    S temp0,temp1,temp2,temp3;
    int input_start ;
    coeffs0=((A * (w_alpha+1.0) - 5 * A) * (w_alpha+1.0) + 8 * A) * (w_alpha+1.0) - 4 * A;
    coeffs1=((A + 2) * w_alpha - (A + 3)) * w_alpha * w_alpha + 1;
    coeffs2=((A + 2) * (1-w_alpha) - (A + 3)) *(1-w_alpha) * (1-w_alpha) + 1;
    coeffs3=((A * (2.0-w_alpha) - 5 * A) * (2.0-w_alpha) + 8 * A) * (2.0-w_alpha) - 4 * A;
    int access_h;
    int access_w;
    for(int k=0;k<4;k++){
      access_h=h_low-1+k;
      access_w=w_low-1;
      if(access_h>input_h-1){access_h=input_h-1;}
      if(access_h<0){access_h=0;}
      if(access_w>input_w-1){access_w=input_w-1;}
      if(access_w<0){access_w=0;}
      input_start = input_w * c * (posn * input_h  + access_h);
      temp0=input[input_start+(access_w * c) + posc];
      access_w=w_low;
      if(access_w>input_w-1){access_w=input_w-1;}
      if(access_w<0){access_w=0;}
      temp1=input[input_start+(access_w * c) + posc];
      access_w=w_low+1;
      if(access_w>input_w-1){access_w=input_w-1;}
      if(access_w<0){access_w=0;}
      temp2=input[input_start+(access_w * c) + posc];
      access_w=w_low+2;
      if(access_w>input_w-1){access_w=input_w-1;}
      if(access_w<0){access_w=0;}
      temp3=input[input_start+(access_w * c) + posc];
      coefficients[k]= coeffs0*temp0 + coeffs1*temp1 + coeffs2*temp2 + coeffs3*temp3;
    }
    coeffs0=((A * (h_alpha+1.0) - 5 * A) * (h_alpha+1.0) + 8 * A) * (h_alpha+1.0) - 4 * A;
    coeffs1=((A + 2) * h_alpha - (A + 3)) * h_alpha * h_alpha + 1;
    coeffs2=((A + 2) * (1-h_alpha) - (A + 3)) *(1-h_alpha) * (1-h_alpha) + 1;
    coeffs3=((A * (2.0-h_alpha) - 5 * A) * (2.0-h_alpha) + 8 * A) * (2.0-h_alpha) - 4 * A;
    S result = static_cast<S>(coefficients[0]*coeffs0+coefficients[1]*coeffs1+coefficients[2]*coeffs2+coefficients[3]*coeffs3);
    output[pos]= result;

  }
  return;
}

template <typename T, typename S>
void CalResizeBicubic(const T *input,const int n, const int c, const int input_h, const int input_w,
const int output_h, const int output_w, const S h_scale,const S w_scale, S *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream)
{ 
  const int wc=output_w*c;
  const int hwc = output_h*wc;
  const int nhwc=n*hwc;
  ResizeBicubic<<<CUDA_BLOCKS(device_id, nhwc), CUDA_THREADS(device_id), 0, cuda_stream>>>(input,n,c,input_h,input_w,output_h,output_w,nhwc,hwc,wc,h_scale,w_scale,half_pixel_centers,output);
  return;
}

template CUDA_LIB_EXPORT void CalResizeBicubic<int8_t, float>(const int8_t *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<uint8_t, float>(const uint8_t *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<int16_t, float>(const int16_t *input,const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<uint16_t, float>(const uint16_t *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale,float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<int32_t, float>(const int32_t *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<int64_t, float>(const int64_t *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<half, float>(const half *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<float, float>(const float *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const float h_scale,const float w_scale, float *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalResizeBicubic<double,double>(const double *input, const int n, const int c, const int input_h, const int input_w,
                  const int output_h, const int output_w, const double h_scale,const double w_scale, double *output,bool half_pixel_centers,const uint32_t &device_id, cudaStream_t cuda_stream);











