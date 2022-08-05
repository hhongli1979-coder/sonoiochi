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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/non_max_suppression_impl.cuh"
#include <limits>
#include <iostream>
#include <algorithm>

__device__ int idx_count_cuda;

int NMSRoundUpPower2(int v) {
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  v++;
  return v;
}


template <typename T>
__inline__ __device__ void Swap(T *lhs, T *rhs) {
  T tmp = lhs[0];
  lhs[0] = rhs[0];
  rhs[0] = tmp;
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
    int correct_index = index_buff[(num - 1) - box_num];  // flip the array around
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
  T x_1 = std::max(boxes[box_A_start + 0], boxes[box_B_start + 0]);
  T y_1 = std::max(boxes[box_A_start + 1], boxes[box_B_start + 1]);
  T x_2 = std::min(boxes[box_A_start + 2], boxes[box_B_start + 2]);
  T y_2 = std::min(boxes[box_A_start + 3], boxes[box_B_start + 3]);
  T width = std::max(x_2 - x_1, T(0));  // in case of no overlap
  T height = std::max(y_2 - y_1, T(0));

  T area1 = (boxes[box_A_start + 2] - boxes[box_A_start + 0]) * (boxes[box_A_start + 3] - boxes[box_A_start + 1]);
  T area2 = (boxes[box_B_start + 2] - boxes[box_B_start + 0]) * (boxes[box_B_start + 3] - boxes[box_B_start + 1]);

  T combined_area = area1 + area2;
  return !(static_cast<float>((width * height) / (combined_area - (width * height))) > (IOU_threshold));
}

// populated return mask (init to all true) and return index array

__global__ void Preprocess(const int num, bool *sel_boxes) {
  for (int box_num = blockIdx.x * blockDim.x + threadIdx.x; box_num < num; box_num += blockDim.x * gridDim.x) {
    sel_boxes[box_num] = true;
  }
}

// Run parallel NMS pass
// Every position in the sel_mask array is updated wit correct IOU decision after being init to all True
template <typename T>
__global__ void NmsReduce(const int num, float *iou_threshold_, T *boxes, int box_size,
                        bool *sel_mask) {
  float iou_threshold = *iou_threshold_;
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


__global__ void CalIdx(int num, int *max_output_size_, bool *sel_boxes, int *index_buff, int *output_ptr){
  int max_output_size = *max_output_size_;
  for (int i = 0; i < num ; ++i) {
    if (!sel_boxes[i]) {
      continue;
    }
    int correct_idx = index_buff[(num-1)-i];
    if (sel_boxes[i] == true && idx_count_cuda < max_output_size){
      output_ptr[idx_count_cuda] = correct_idx;
      idx_count_cuda += 1;
    }
  }
  // if (idx_count_cuda < max_output_size){
  //   for (int j = idx_count_cuda; j < num ; ++j) 
  //     output_ptr[j] = -1;
  // }
}



//Reduce pass runs on 1 block to allow thread sync
__global__ void NmsReducePass(const int num, bool *sel_boxes, bool *sel_mask) {
  // loop over every box in order of high to low confidence score
  for (int i = 0; i < num - 1; ++i) {
    if (!sel_boxes[i]) {
      continue;
    }
    // every thread handles a different set of boxes (per all boxes in order)
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < num; j += blockDim.x * gridDim.x) {
      sel_boxes[j] = sel_boxes[j] && sel_mask[i * num + j];
    }
    __syncthreads();  // sync all threads before moving all active threads to next iteration
  }
}

// Sorting function based on BitonicSort from TopK kernel
template <typename S>
__global__ void NmsBitonicSortByKeyKernel(const int outer, const int inner, const int ceil_power2, S *scores, S *data_buff, int *index_buff) {
  // input为scores， data_buff为boxes输出，index_buff为index输出，box_size为score大小
  for (int i = threadIdx.x; i < ceil_power2; i += blockDim.x) {
    data_buff[i] = (i < inner) ? scores[i] : std::numeric_limits<S>::max();
    index_buff[i] = i;
  }
//  && scores[i]>=scores_threshold

  __syncthreads();

  for (size_t i = 2; i <= ceil_power2; i <<= 1) {
    for (size_t j = (i >> 1); j > 0; j >>= 1) {
      for (size_t tid = threadIdx.x; tid < ceil_power2; tid += blockDim.x) {
        size_t tid_comp = tid ^ j;
        if (tid_comp > tid) {
          if ((tid & i) == 0) {
            if (data_buff[tid] > data_buff[tid_comp]) {
              Swap(&data_buff[tid], &data_buff[tid_comp]);
              Swap(&index_buff[tid], &index_buff[tid_comp]);
            }
          } else {
            if (data_buff[tid] < data_buff[tid_comp]) {
              Swap(&data_buff[tid], &data_buff[tid_comp]);
              Swap(&index_buff[tid], &index_buff[tid_comp]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

}

template <typename S>
__global__ void SelectIf(const int num, S *data_buff, int *index_buff, float *scores_threshold_, bool *sel_mask){
  float scores_threshold = *scores_threshold_;
  for (int box_num = blockIdx.x * blockDim.x + threadIdx.x; box_num < num; box_num += blockDim.x * gridDim.x){
    if(data_buff[box_num] < static_cast<S>(scores_threshold)){
      int correct_idx = num - 1 - box_num;
      sel_mask[correct_idx] = false;
    }
  }
}

template <typename S>
__global__ void print_device(int idx,  S *data_buff, S *test){
  S t;
  t = data_buff[idx];
  test = &t;
}


template <typename S>
void CalSort(const int num, S *scores, S *data_buff, int *index_buff, int box_size, cudaStream_t cuda_stream) {
    std::cout<<"CalSort"<<std::endl;
    int ceil_p_2 = NMSRoundUpPower2(num);
    int thread = std::min(ceil_p_2, GET_THREADS); 

    NmsBitonicSortByKeyKernel<<<1, thread, 0, cuda_stream>>>(1, num, ceil_p_2, scores, data_buff, index_buff);
    
}




template <typename T>
void CalPreprocess(const int num, T *boxes_in, 
                        int *index_buff, int box_size, T *boxes, bool *sel_mask, bool *sel_boxes, cudaStream_t cuda_stream) {
    int total_val = num * num;
    SelMaskInit<<<GET_BLOCKS(total_val), GET_THREADS, 0, cuda_stream>>>(total_val, sel_mask);
    // default for flipping boxes -> false (provision available to flip if API updated)
    std::cout<<"boxes_in"<<std::endl;
    T box_in[num][4];
    cudaMemcpy(&box_in, boxes_in, sizeof(T)*num*4, cudaMemcpyDeviceToHost);
    for (int i=0;i<num;i++){
      for(int j=0;j<4;j++)
        std::cout<<static_cast<float>(box_in[i][j])<<" ";
      std::cout<<std::endl;
    }
    SortBoxesDesc<<<GET_BLOCKS(num), GET_THREADS, 0, cuda_stream>>>(boxes_in, boxes, index_buff, num, box_size, false);
    Preprocess<<<GET_BLOCKS(num), GET_THREADS, 0, cuda_stream>>>(num, sel_boxes);
    
    std::cout<<"boxes"<<std::endl;
    T box[num][4];
    cudaMemcpy(&box, boxes, sizeof(T)*num*4, cudaMemcpyDeviceToHost);
    for (int i=0;i<num;i++){
      for(int j=0;j<4;j++)
        std::cout<<static_cast<float>(box[i][j])<<" ";
      std::cout<<std::endl;
    }

    // std::cout<<"mask"<<std::endl;
    // bool mask[num];
    // cudaMemcpy(&mask, sel_boxes, sizeof(bool)*num, cudaMemcpyDeviceToHost);
    // for (int i=0;i<num;i++)
    //   std::cout<<mask[i]<<std::endl;

}

template <typename T, typename S>
int CalNms(const int num_input, float *iou_threshold_, float *scores_threshold, int *max_output_size_, T *boxes, int *index_buff, S *data_buff, int box_size, bool *sel_mask, bool *sel_boxes, int *output_ptr,
            cudaStream_t cuda_stream) {
  int sel_mask_size = num_input * num_input;
  NmsReduce<<<GET_BLOCKS(sel_mask_size), GET_THREADS, 0, cuda_stream>>>(num_input, iou_threshold_, boxes, box_size, sel_mask);
  NmsReducePass<<<1, GET_THREADS, 0, cuda_stream>>>(num_input, sel_boxes, sel_mask);
  SelectIf<<<GET_BLOCKS(num_input), GET_THREADS, 0, cuda_stream>>>(num_input, data_buff, index_buff, scores_threshold, sel_boxes);
  std::cout<<"mask"<<std::endl;
  bool mask[num_input];
  cudaMemcpy(&mask, sel_boxes, sizeof(bool)*num_input, cudaMemcpyDeviceToHost);
  for (int i=0;i<num_input;i++)
    std::cout<<mask[i]<<std::endl;
  int idx_count = 0;
  cudaMemcpyToSymbol(idx_count_cuda, &idx_count, sizeof(int));
  CalIdx<<<1, 1, 0, cuda_stream>>>(num_input, max_output_size_, sel_boxes, index_buff, output_ptr);
  // cudaMemcpy(&idx_count, idx_count_cuda, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpyFromSymbol(&idx_count, idx_count_cuda, sizeof(int));
  return idx_count;
  }

template <typename T, typename S>
int DoNms(const int num_input, S *scores, T *boxes_in, float *iou_threshold_, float *scores_threshold_, int *index_buff, S *data_buff, int *max_output_size_,
        int box_size, T *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream){
    // const int num_input_ = boxes_in->shape()[0];
    std::cout<<"DoNms"<<std::endl;
    CalSort(num_input, scores, data_buff, index_buff, box_size, reinterpret_cast<cudaStream_t>(cuda_stream));
    // std::cout<<limited_boxes_num<<std::endl;
    CalPreprocess(num_input, boxes_in, index_buff, box_size, boxes, sel_mask, box_mask, reinterpret_cast<cudaStream_t>(cuda_stream));
    std::cout<<"10"<<std::endl;
    int output_size = CalNms(num_input, iou_threshold_, scores_threshold_, max_output_size_, boxes, index_buff, data_buff, box_size, sel_mask, box_mask, output_ptr, reinterpret_cast<cudaStream_t>(cuda_stream));
    std::cout<<"output"<<std::endl;
    int output[output_size];
    cudaMemcpy(&output, output_ptr, sizeof(int)*output_size, cudaMemcpyDeviceToHost);
    for (int i=0;i<output_size;i++)
      std::cout<<output[i]<<std::endl;
    return output_size;
}



template CUDA_LIB_EXPORT int DoNms<float,float>(const int num_input, float *scores, float *boxes_in,float *iou_threshold_, float *scores_threshold_,
                                                  int *index_buff, float *data_buff, int *max_output_size_, int box_size, float *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<float,half>(const int num_input, half *scores, float *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, half *data_buff, int *max_output_size_, int box_size, float *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<float,double>(const int num_input, double *scores, float *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, double *data_buff, int *max_output_size_, int box_size, float *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half,float>(const int num_input, float *scores, half *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, float *data_buff, int *max_output_size_, int box_size, half *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half,half>(const int num_input, half *scores, half *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, half *data_buff, int *max_output_size_, int box_size, half *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<half,double>(const int num_input, double *scores, half *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, double *data_buff, int *max_output_size_, int box_size, half *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<double,float>(const int num_input, float *scores, double *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, float *data_buff, int *max_output_size_, int box_size, double *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<double,half>(const int num_input, half *scores, double *boxes_in, float *iou_threshold_, float *scores_threshold_, 
                                                  int *index_buff, half *data_buff, int *max_output_size_, int box_size, double *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int DoNms<double,double>(const int num_input, double *scores, double *boxes_in, float *iou_threshold_, float *scores_threshold, 
                                                  int *index_buff, double *data_buff, int *max_output_size_, int box_size, double *boxes, bool *sel_mask, bool *box_mask, int *output_ptr, cudaStream_t cuda_stream);
