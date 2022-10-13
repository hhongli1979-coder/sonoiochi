/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <vector>
#include <limits>
#include <iostream>
#include <algorithm>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/non_max_suppressionv3_impl.cuh"

template <typename T>
__inline__ __device__ void Swap(T *lhs, T *rhs) {
  T tmp = lhs[0];
  lhs[0] = rhs[0];
  rhs[0] = tmp;
}

template <typename T>
__inline__ __device__ T max(T x, T y) {
  if (x > y) {
    return x;
  } else {
    return y;
  }
}

template <typename T>
__inline__ __device__ T min(T x, T y) {
  if (x < y) {
    return x;
  } else {
    return y;
  }
}

// Initialize per row mask array to all true
__global__ void SelMaskInit(int numSq, bool *sel_mask) {
  for (int mat_pos = blockIdx.x * blockDim.x + threadIdx.x; mat_pos < numSq; mat_pos += blockDim.x * gridDim.x) {
    sel_mask[mat_pos] = true;
  }
}

// copy data from input to output array sorted by indices returned from bitonic sort
// flips boxes if asked to,  default - false -> if (x1/y1 > x2/y2)
template <typename T>
__global__ void SortBoxesDesc(T *boxes_in, T *boxes, int *index_buff, const int num, int box_size,
                              bool flip_mode = false) {
  for (int box_num = blockIdx.x * blockDim.x + threadIdx.x; box_num < num; box_num += blockDim.x * gridDim.x) {
    int correct_index = index_buff[box_num];  // flip the array around
    int correct_arr_start = correct_index * box_size;
    int current_arr_start = box_num * box_size;
    if (flip_mode) {  // flip boxes
      // check x
      if (boxes_in[correct_arr_start + 0] > boxes_in[correct_arr_start + 2]) {
        boxes[current_arr_start + 0] = boxes_in[correct_arr_start + 2];
        boxes[current_arr_start + 2] = boxes_in[correct_arr_start + 0];
      } else {
        boxes[current_arr_start + 0] = boxes_in[correct_arr_start + 0];
        boxes[current_arr_start + 2] = boxes_in[correct_arr_start + 2];
      }
      // check y
      if (boxes_in[correct_arr_start + 1] > boxes_in[correct_arr_start + 3]) {
        boxes[current_arr_start + 1] = boxes_in[correct_arr_start + 3];
        boxes[current_arr_start + 3] = boxes_in[correct_arr_start + 1];
      } else {
        boxes[current_arr_start + 1] = boxes_in[correct_arr_start + 1];
        boxes[current_arr_start + 3] = boxes_in[correct_arr_start + 3];
      }
    } else {  // default behaviour, don't flip
      for (int x = 0; x < 4; x++) {
        boxes[current_arr_start + x] = boxes_in[correct_arr_start + x];
      }
    }
  }
}

template <typename T>
__inline__ __device__ bool IouDecision(T *boxes, int box_A_ix, int box_B_ix, int box_A_start, int box_B_start,
                                       float IOU_threshold) {
  T x_1 = max(boxes[box_A_start + 0], boxes[box_B_start + 0]);
  T y_1 = max(boxes[box_A_start + 1], boxes[box_B_start + 1]);
  T x_2 = min(boxes[box_A_start + 2], boxes[box_B_start + 2]);
  T y_2 = min(boxes[box_A_start + 3], boxes[box_B_start + 3]);
  T width = max(x_2 - x_1, T(0));  // in case of no overlap
  T height = max(y_2 - y_1, T(0));

  T area1 = (boxes[box_A_start + 2] - boxes[box_A_start + 0]) * (boxes[box_A_start + 3] - boxes[box_A_start + 1]);
  T area2 = (boxes[box_B_start + 2] - boxes[box_B_start + 0]) * (boxes[box_B_start + 3] - boxes[box_B_start + 1]);

  T combined_area = area1 + area2;
  return !((width * height) / (combined_area - (width * height)) > static_cast<T>(IOU_threshold));
}

__global__ void Preprocess(const int num, bool *sel_boxes) {
  for (int box_num = blockIdx.x * blockDim.x + threadIdx.x; box_num < num; box_num += blockDim.x * gridDim.x) {
    sel_boxes[box_num] = true;
  }
}

// Run parallel NMS pass
// Every position in the sel_mask array is updated wit correct IOU decision after being init to all True
template <typename T>
__global__ void NmsReduce(const int num, float iou_threshold, T *boxes, int box_size, bool *sel_mask) {
  int box_i, box_j, box_i_start_index, box_j_start_index;  // actual input data indexing
  for (int mask_index = blockIdx.x * blockDim.x + threadIdx.x; mask_index < num * num;
       mask_index += blockDim.x * gridDim.x) {
    box_i = mask_index / num;                // row in 2d sel_mask array
    box_j = mask_index % num;                // col in 2d sel_mask array
    if (box_j > box_i) {                     // skip when box_j index lower/equal to box_i - will remain true
      box_i_start_index = box_i * box_size;  // adjust starting indices
      box_j_start_index = box_j * box_size;
      sel_mask[mask_index] = IouDecision(boxes, box_i, box_j, box_i_start_index, box_j_start_index, iou_threshold);
    }
  }
}

template <typename T>
__global__ void SelectIf(const int num, T *data_buff, int *index_buff, float score_threshold, bool *sel_boxes) {
  for (int box_num = blockIdx.x * blockDim.x + threadIdx.x; box_num < num; box_num += blockDim.x * gridDim.x) {
    if (!(data_buff[box_num] > (static_cast<T>(score_threshold)))) {
      sel_boxes[box_num] = false;
    }
  }
}

template <typename T>
__global__ void init_buff(const int num, T *scores, T *data_buff, int *index_buff) {
  for (int mat_pos = blockIdx.x * blockDim.x + threadIdx.x; mat_pos < num; mat_pos += blockDim.x * gridDim.x) {
    data_buff[mat_pos] = scores[mat_pos];
    index_buff[mat_pos] = mat_pos;
  }
}

template <typename T>
void CalSort(const int num, T *scores, T *data_buff, int *index_buff, int box_size, cudaStream_t cuda_stream) {
  init_buff<<<GET_BLOCKS(num), GET_THREADS, 0, cuda_stream>>>(num, scores, data_buff, index_buff);
  auto policy = thrust::cuda::par.on(cuda_stream);
  thrust::stable_sort_by_key(policy, thrust::device_pointer_cast(data_buff),
                             thrust::device_pointer_cast(data_buff) + num, thrust::device_pointer_cast(index_buff),
                             thrust::greater<T>());
}

template <typename T>
void CalPreprocess(const int num, T *boxes_in, int *index_buff, int box_size, T *boxes, bool *sel_mask, bool *sel_boxes,
                   cudaStream_t cuda_stream) {
  int total_val = num * num;
  SelMaskInit<<<GET_BLOCKS(total_val), GET_THREADS, 0, cuda_stream>>>(total_val, sel_mask);
  SortBoxesDesc<<<GET_BLOCKS(num), GET_THREADS, 0, cuda_stream>>>(boxes_in, boxes, index_buff, num, box_size, true);
  Preprocess<<<GET_BLOCKS(num), GET_THREADS, 0, cuda_stream>>>(num, sel_boxes);
}

template <typename T, typename S>
int CalNms(const int num_input, float iou_threshold_, float score_threshold, S max_output_size_, T *boxes,
           int *index_buff, T *data_buff, int box_size, bool *sel_mask, bool *sel_boxes, int *output_ptr,
           cudaStream_t cuda_stream) {
  int sel_mask_size = num_input * num_input;
  SelectIf<<<GET_BLOCKS(num_input), GET_THREADS, 0, cuda_stream>>>(num_input, data_buff, index_buff, score_threshold,
                                                                   sel_boxes);
  NmsReduce<<<GET_BLOCKS(sel_mask_size), GET_THREADS, 0, cuda_stream>>>(num_input, iou_threshold_, boxes, box_size,
                                                                        sel_mask);
  bool *sel_mask_host = reinterpret_cast<bool *>(malloc(num_input * num_input * sizeof(bool)));
  cudaMemcpyAsync(sel_mask_host, sel_mask, num_input * num_input * sizeof(bool), cudaMemcpyDeviceToHost);
  bool *sel_boxes_host = reinterpret_cast<bool *>(malloc(num_input * sizeof(bool)));
  cudaMemcpyAsync(sel_boxes_host, sel_boxes, num_input * sizeof(bool), cudaMemcpyDeviceToHost);
  std::vector<int> index_buff_host(num_input);
  cudaMemcpyAsync(index_buff_host.data(), index_buff, num_input * sizeof(int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < num_input - 1; ++i) {
    if (sel_boxes_host[i]) {
      for (int j = i + 1; j < num_input; j += 1) {
        if (!(sel_mask_host[i * num_input + j])) {
          sel_boxes_host[j] = false;
        }
      }
    }
  }
  int max_output_size = static_cast<int32_t>(max_output_size_);
  int idx_count = 0;
  std::vector<int> output_host(idx_count);
  for (int i = 0; i < num_input; i++) {
    if (sel_boxes_host[i] && idx_count < max_output_size) {
      int correct_idx = index_buff_host[i];
      output_host.push_back(correct_idx);
      idx_count += 1;
    }
  }
  output_host.resize(idx_count);
  free(sel_mask_host);
  free(sel_boxes_host);
  cudaMemcpy(output_ptr, output_host.data(), idx_count * sizeof(int), cudaMemcpyHostToDevice);
  return idx_count;
}

template <typename T, typename M, typename S>
int DoNms(const int num_input, T *scores, T *boxes_in, M iou_threshold_, M score_threshold_, int *index_buff,
          T *data_buff, S max_output_size_, int box_size, T *boxes, bool *sel_mask, bool *box_mask, int *output_ptr,
          cudaStream_t cuda_stream) {
  float iou_threshold = static_cast<float>(iou_threshold_);
  float score_threshold = static_cast<float>(score_threshold_);
  CalSort(num_input, scores, data_buff, index_buff, box_size, reinterpret_cast<cudaStream_t>(cuda_stream));
  CalPreprocess(num_input, boxes_in, index_buff, box_size, boxes, sel_mask, box_mask,
                reinterpret_cast<cudaStream_t>(cuda_stream));
  int output_size = CalNms(num_input, iou_threshold, score_threshold, max_output_size_, boxes, index_buff, data_buff,
                           box_size, sel_mask, box_mask, output_ptr, reinterpret_cast<cudaStream_t>(cuda_stream));
  return output_size;
}

template CUDA_LIB_EXPORT int DoNms<float, float, int>(const int num_input, float *scores, float *boxes_in,
                                                      float iou_threshold_, float score_threshold_, int *index_buff,
                                                      float *data_buff, int max_output_size_, int box_size,
                                                      float *boxes, bool *sel_mask, bool *box_mask, int *output_ptr,
                                                      cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<float, float, int64_t>(const int num_input, float *scores, float *boxes_in,
                                                          float iou_threshold_, float score_threshold_, int *index_buff,
                                                          float *data_buff, int64_t max_output_size_, int box_size,
                                                          float *boxes, bool *sel_mask, bool *box_mask, int *output_ptr,
                                                          cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half, float, int>(const int num_input, half *scores, half *boxes_in,
                                                     float iou_threshold_, float score_threshold_, int *index_buff,
                                                     half *data_buff, int max_output_size_, int box_size, half *boxes,
                                                     bool *sel_mask, bool *box_mask, int *output_ptr,
                                                     cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half, float, int64_t>(const int num_input, half *scores, half *boxes_in,
                                                         float iou_threshold_, float score_threshold_, int *index_buff,
                                                         half *data_buff, int64_t max_output_size_, int box_size,
                                                         half *boxes, bool *sel_mask, bool *box_mask, int *output_ptr,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<float, half, int>(const int num_input, float *scores, float *boxes_in,
                                                     half iou_threshold_, half score_threshold_, int *index_buff,
                                                     float *data_buff, int max_output_size_, int box_size, float *boxes,
                                                     bool *sel_mask, bool *box_mask, int *output_ptr,
                                                     cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<float, half, int64_t>(const int num_input, float *scores, float *boxes_in,
                                                         half iou_threshold_, half score_threshold_, int *index_buff,
                                                         float *data_buff, int64_t max_output_size_, int box_size,
                                                         float *boxes, bool *sel_mask, bool *box_mask, int *output_ptr,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half, half, int>(const int num_input, half *scores, half *boxes_in,
                                                    half iou_threshold_, half score_threshold_, int *index_buff,
                                                    half *data_buff, int max_output_size_, int box_size, half *boxes,
                                                    bool *sel_mask, bool *box_mask, int *output_ptr,
                                                    cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half, half, int64_t>(const int num_input, half *scores, half *boxes_in,
                                                        half iou_threshold_, half score_threshold_, int *index_buff,
                                                        half *data_buff, int64_t max_output_size_, int box_size,
                                                        half *boxes, bool *sel_mask, bool *box_mask, int *output_ptr,
                                                        cudaStream_t cuda_stream);
