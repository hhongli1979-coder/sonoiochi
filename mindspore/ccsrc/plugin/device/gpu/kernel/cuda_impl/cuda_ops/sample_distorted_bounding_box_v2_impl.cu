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


#include <algorithm>
#include <random>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sample_distorted_bounding_box_v2_impl.cuh"

__device__ bool dev_error_res = false;
template<typename T>
__global__ void GenerateRandomCropKernel(int seed, curandState *globalState, T *image_size,
                                         float min_area_range, float max_area_range, float ms_min_sample_aspect_ratio,
                                         float ms_max_sample_aspect_ratio, int *output, int max_attempt) {
  const float ms_bias = 0.5;
  const int ms_original_height = static_cast<int>(image_size[0]);
  const int ms_original_width = static_cast<int>(image_size[1]);
  const float ms_min_area = min_area_range * ms_original_width * ms_original_height;
  const float ms_max_area = max_area_range * ms_original_width * ms_original_height;
  #pragma unroll
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (max_attempt); i += blockDim.x * gridDim.x) {
    curand_init(seed, i, 0, &globalState[i]);
    float sample_aspect_ratio = curand_uniform(&globalState[i]) *
          (ms_max_sample_aspect_ratio - ms_min_sample_aspect_ratio) + ms_min_sample_aspect_ratio;

    int min_height = static_cast<int>(ms_original_height * min_area_range);
    int max_height = static_cast<int>(ms_original_height * max_area_range);

    int max_width = static_cast<int>(max_height * sample_aspect_ratio);
    if (max_width > ms_original_width) {
      const float kEps = 0.0000001;
      max_height = static_cast<int>((ms_original_width + ms_bias - kEps) / sample_aspect_ratio);
      if ((max_height * sample_aspect_ratio) > ms_original_width) {
        max_height -= 1;
      }
    }

    max_height = min(max_height, ms_original_height);
    min_height = min(min_height, max_height);

    if (min_height < max_height) {
        min_height += static_cast<int>(curand_uniform(&globalState[i]) * (max_height - min_height));
    }
    int width = static_cast<int>(min_height * sample_aspect_ratio);
    float area = static_cast<float>(width * min_height);

    if (area < ms_min_area) {
      min_height += 1;
      width = static_cast<int>(min_height * sample_aspect_ratio);
      area = width * min_height;
    }

    if (area > ms_max_area) {
      min_height -= 1;
      width = static_cast<int>(min_height * sample_aspect_ratio);
      area = width * min_height;
    }
    if (area < ms_min_area || area > ms_max_area || width > ms_original_width || min_height > ms_original_height ||
      width <= 0 || min_height <= 0) {
      return;
    }

    int y = 0;
    if (min_height < ms_original_height) {
      y = static_cast<int>(curand_uniform(&globalState[i]) * (ms_original_height - min_height));
    }
    int x = 0;
    if (width < ms_original_width) {
      x = static_cast<int>(curand_uniform(&globalState[i]) * (ms_original_width - width));
    }

    const int left_x = i * 4;
    const int left_y = i * 4 + 1;
    const int right_x = i * 4 + 2;
    const int right_y = i * 4 + 3;

    output[left_x] = x;
    output[left_y] = y;
    output[right_x] = x + width;
    output[right_y] = y + min_height;
  }
  dev_error_res = true;
  return;
}

template<typename T>
void SampleDistortedBoundingBoxV2(T *image_size, int seed, int seed2, float ms_min_sample_aspect_ratio,
            float ms_max_sample_aspect_ratio, float min_area_range, float max_area_range, int max_attempts,
            bool use_image_if_no_bounding_boxes, int *output, curandState *globalState, cudaStream_t cuda_stream) {
  int RNG_seed = 0;
  std::random_device rd;
  if (seed2 != 0) {
    RNG_seed = seed2;
  } else if (seed != 0) {
    RNG_seed = seed;
  } else {
    RNG_seed = static_cast<int>(rd());
  }
  GenerateRandomCropKernel<<<GET_BLOCKS(max_attempts), GET_THREADS, 0, cuda_stream>>>
               (RNG_seed, globalState, image_size, min_area_range, max_area_range,
                ms_min_sample_aspect_ratio, ms_max_sample_aspect_ratio, output, max_attempts);
  return;
}



template CUDA_LIB_EXPORT void SampleDistortedBoundingBoxV2<uint8_t>(uint8_t *image_size,
            int seed, int seed2, float ms_min_sample_aspect_ratio, float ms_max_sample_aspect_ratio,
            float min_area_range, float max_area_range, int max_attempts, bool use_image_if_no_bounding_boxes,
            int *output, curandState *globalState, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SampleDistortedBoundingBoxV2<int8_t>(int8_t *image_size,
            int seed, int seed2, float ms_min_sample_aspect_ratio, float ms_max_sample_aspect_ratio,
            float min_area_range, float max_area_range, int max_attempts, bool use_image_if_no_bounding_boxes,
            int *output, curandState *globalState, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SampleDistortedBoundingBoxV2<int16_t>(int16_t *image_size,
            int seed, int seed2, float ms_min_sample_aspect_ratio, float ms_max_sample_aspect_ratio,
            float min_area_range, float max_area_range, int max_attempts, bool use_image_if_no_bounding_boxes,
            int *output, curandState *globalState, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SampleDistortedBoundingBoxV2<int32_t>(int32_t *image_size,
            int seed, int seed2, float ms_min_sample_aspect_ratio, float ms_max_sample_aspect_ratio,
            float min_area_range, float max_area_range, int max_attempts, bool use_image_if_no_bounding_boxes,
            int *output, curandState *globalState, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SampleDistortedBoundingBoxV2<int64_t>(int64_t *image_size,
            int seed, int seed2, float ms_min_sample_aspect_ratio, float ms_max_sample_aspect_ratio,
            float min_area_range, float max_area_range, int max_attempts, bool use_image_if_no_bounding_boxes,
            int *output, curandState *globalState, cudaStream_t cuda_stream);
