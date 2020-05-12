/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_UNSORTED_SEGMENT_SUM_H_
#define MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_UNSORTED_SEGMENT_SUM_H_
template <typename T>
void FillDeviceArray(const size_t input_size, T* addr,  const float value,  cudaStream_t cuda_stream) ;
template <typename T>
void CalUnsortedSegmentSum(const int size, T *data, const int *segment_ids, const int input_outer_dims_size,
                           const int output_outer_dims_size, T *output, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_UNSORTED_SEGMENT_SUM_H_
