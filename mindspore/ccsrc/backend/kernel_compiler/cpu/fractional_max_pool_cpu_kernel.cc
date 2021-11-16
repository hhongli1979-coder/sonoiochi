/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/cpu/fractional_max_pool_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputsNum = 1;
constexpr size_t kOutputsNum = 3;
const int64_t kParallelDataNum = 1024 * 1024;
}  // namespace

void FractionalMaxPoolCPUKernel::InitKernel(const CNodePtr &kernel_node){
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  if(input_shape_.size() != 4){
    MS_LOG(ERROR) << "tensor_in must be 4-dimensional.";
  }
  for (size_t i = 0; i < input_shape_.size(); i++) {   
    if(input_shape_[i] <= 0){
      MS_LOG(EXCEPTION) << "FractionalMaxPool: expected input to have non-empty spatial dimensions, "
                            "but input has sizes "<<input_shape_[i]<<" with dimension "<< i <<" being empty.";
    }
  }
  pooling_ratio_ = AnfAlgo::GetNodeAttr<std::vector<float>>(kernel_node, "pooling_ratio");
  if(pooling_ratio_.size() != 4){
    MS_LOG(ERROR) << "The size of pooling_ratio must be 4, but got "<<pooling_ratio_.size()<<".";
  }
  if(pooling_ratio_[0] != (float)1.0 || pooling_ratio_[3] != (float)1.0){
    MS_LOG(ERROR) << "FractionalMaxPool is not yet supported on the batch nor channel "
                      "dimension.The first and last elements of pooling ratio must be 1.0.";
  }
  pseudo_random_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "pseudo_random");
  overlapping_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "overlapping");
  deterministic_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "deterministic");
  auto prim = AnfAlgo::GetCNodePrimitive(kernel_node);
  MS_EXCEPTION_IF_NULL(prim);
  seed_ = LongToInt(GetValue<int64_t>(prim->GetAttr("seed")));
  seed2_ = LongToInt(GetValue<int64_t>(prim->GetAttr("seed2")));
}

bool FractionalMaxPoolCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> & ,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.size() != kInputsNum || outputs.size() != kOutputsNum) {
    MS_LOG(EXCEPTION) << "FractionalMaxPool check input and output number failed.";
  }
  if (dtype_ == kNumberTypeInt32) {
    FractionalMaxPoolLaunch<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    FractionalMaxPoolLaunch<int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    FractionalMaxPoolLaunch<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    FractionalMaxPoolLaunch<double>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "FractionalMaxPool kernel data type " << TypeIdLabel(dtype_) << " not support.";
    return false;
  }
  return true;
}

static std::vector<int64_t> GeneratePoolingSequencePseudoRandom(
    int input_length, int output_length, int64_t seed) {
  std::vector<int64_t> cum_seq(output_length + 1, 0);
  std::vector<int64_t> diff(output_length, 0);
  double alpha = static_cast<double>(input_length) / output_length;
  int k = input_length / output_length;
  //u is a random number in (0,1)
  double u_max1 = (k + 2) / alpha - 1;
  double u_max2 = (input_length + 1 - k) / alpha - (output_length - 1);
  double max_u = std::min(u_max1, u_max2);
  std::default_random_engine random(seed);
  std::uniform_real_distribution<double> dis2(0.0, 1.0);
  const double u = dis2(random) * max_u;
  cum_seq[0] = 1;
  cum_seq[output_length] = input_length + 1;
  for (int i = 1; i < output_length; ++i) {
    cum_seq[i] = static_cast<int>(ceil(alpha * (i + u)));
  }
  for (int i = 0; i < output_length; ++i) {
    diff[i] = cum_seq[i + 1] - cum_seq[i];
  }
  return diff;
}

static std::vector<int64_t> GeneratePoolingSequenceRandom(int input_length,
                                                          int output_length,
                                                          int64_t seed) {
  int k = input_length / output_length;
  int num_random_spot = input_length % output_length;
  std::vector<int64_t> diff(output_length, k);
  for (int i = 0; i < num_random_spot; ++i) {
    diff[i] += 1;
  }
  std::srand(seed);
  random_shuffle(diff.begin(), diff.end());
  return diff;
}

std::vector<int64_t> GeneratePoolingSequence(int input_length,
                                             int output_length,
                                             bool pseudo_random, int64_t seed) {
  std::vector<int64_t> diff;
  if (input_length % output_length == 0) {
    diff = std::vector<int64_t>(output_length, input_length / output_length);
  }
  if (pseudo_random) {
    diff =
        GeneratePoolingSequencePseudoRandom(input_length, output_length, seed);
  } else {
    diff = GeneratePoolingSequenceRandom(input_length, output_length, seed);
  }
  int k = input_length / output_length;
  for (int i = 0; i < output_length; i++) {
    if (diff[i] < k || diff[i] > k + 1) {
      MS_LOG(EXCEPTION) << "FractionalMaxPool kernel GeneratePoolingSequence diff[" << i <<"] is error";
    }
  }
  std::vector<int64_t> cum_seq(output_length + 1, 0);
  for (size_t i = 1; i < cum_seq.size(); ++i) {
    cum_seq[i] = cum_seq[i - 1] + diff[i - 1];
  }
  return cum_seq;
}

template <typename T>
void FractionalMaxPoolCPUKernel::FractionalMaxPoolLaunch(const std::vector<AddressPtr> &inputs,
                                                         const std::vector<AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  T *input_ptr = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_ptr);
  T *output_ptr = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_ptr);
  int64_t *row_pooling_sequence_ptr = reinterpret_cast<int64_t *>(outputs[1]->addr);
  MS_EXCEPTION_IF_NULL(row_pooling_sequence_ptr);
  int64_t *col_pooling_sequence_ptr = reinterpret_cast<int64_t *>(outputs[2]->addr);
  MS_EXCEPTION_IF_NULL(col_pooling_sequence_ptr);
  constexpr int tensor_in_and_out_dims = 4;
  for(int i = 0; i < tensor_in_and_out_dims; i++){
    output_shape_[i] = static_cast<int>(std::floor(input_shape_[i] / pooling_ratio_[i]));
    if(output_shape_[i] <= 0){
      MS_LOG(EXCEPTION) << "FractionalMaxPool kernel outputsize[" << i << "] cannot be 0.";
    }
  }
  if (deterministic_) {
    // If both seeds are not set when deterministic is true, force set seeds.
    if ((seed_ == 0) && (seed2_ == 0)) {
      seed_ = rand();
      seed2_ = rand();
    }
  } else {
    if((seed_ != 0) || (seed2_ != 0)){
      MS_LOG(EXCEPTION) << "Both seed and seed2 should be 0 if deterministic is false.";
    }
    seed_ = rand();
    seed2_ = rand();
  }
  if (seed_ == 0 && seed2_ != 0) {
    seed_ = seed2_;
  }
  // Generate pooling sequence.
  std::vector<int64_t> height_cum_seq;
  std::vector<int64_t> width_cum_seq;
  height_cum_seq = GeneratePoolingSequence(input_shape_[1], output_shape_[1],
                                           pseudo_random_, seed_);
  width_cum_seq = GeneratePoolingSequence(input_shape_[2], output_shape_[2],
                                          pseudo_random_, seed_);
  for (size_t i = 0; i < height_cum_seq.size(); ++i) {
    *(row_pooling_sequence_ptr + i) = height_cum_seq[i];
  }
  for (size_t i = 0; i < width_cum_seq.size(); ++i) {
    *(col_pooling_sequence_ptr + i) = width_cum_seq[i];
  }
  const int64_t height_max = input_shape_[1] - 1;
  const int64_t width_max = input_shape_[2] - 1;
  const int64_t depth_max = input_shape_[3] - 1;
  size_t data_num = inputs[0]->size / sizeof(T);  
  
  if(data_num < kParallelDataNum){
    for (size_t b = 0; b < input_shape_[0]; ++b) {
      // height sequence.
      for (size_t hs = 0; hs < height_cum_seq.size() - 1; ++hs) {
        // height start and end.
        const int64_t height_start = height_cum_seq[hs];
        int64_t height_end =
            overlapping_ ? height_cum_seq[hs + 1] : height_cum_seq[hs + 1] - 1;
        height_end = std::min(height_end, height_max);
        // width sequence.
        for (size_t ws = 0; ws < width_cum_seq.size() - 1; ++ws) {
          for (int64_t c = 0; c <= depth_max; ++c) {
            const int64_t out_offset =
                ((b * output_shape_[1] + hs) * output_shape_[2] + ws) *
                    output_shape_[3] +
                c;
            // Initializes the output tensor with MIN<T>.
            T max = std::numeric_limits<T>::lowest();
            // width start and end.
            const int64_t width_start = width_cum_seq[ws];
            int64_t width_end =
                overlapping_ ? width_cum_seq[ws + 1] : width_cum_seq[ws + 1] - 1;
            width_end = std::min(width_end, width_max);
            for (int64_t h = height_start; h <= height_end; ++h) {
              for (int64_t w = width_start; w <= width_end; ++w) {
                const int64_t in_offset =
                    ((b * input_shape_[1] + h) * input_shape_[2] + w) *
                        output_shape_[3] +
                    c;
                max = max > *(input_ptr + in_offset) ? max : *(input_ptr + in_offset);
              }
            }
            *(output_ptr + out_offset) = max;
          }
        }
      }
    }
  } else{
    for (size_t b = 0; b < input_shape_[0]; ++b) {
      // height sequence.
      uint64_t height_cum_len = height_cum_seq.size() - 1;
      auto shard_fractional_max_pool = [&](size_t start, size_t end) {
        for (size_t hs = start; hs < end; ++hs) {
          // height start and end.
          const int64_t height_start = height_cum_seq[hs];
          int64_t height_end =
              overlapping_ ? height_cum_seq[hs + 1] : height_cum_seq[hs + 1] - 1;
          height_end = std::min(height_end, height_max);
          // width sequence.
          for (size_t ws = 0; ws < width_cum_seq.size() - 1; ++ws) {
            for (int64_t c = 0; c <= depth_max; ++c) {
              const int64_t out_offset =
                  ((b * output_shape_[1] + hs) * output_shape_[2] + ws) *
                      output_shape_[3] +
                  c;
              // Initializes the output tensor with MIN<T>.
              T max = std::numeric_limits<T>::lowest();
              // width start and end.
              const int64_t width_start = width_cum_seq[ws];
              int64_t width_end =
                  overlapping_ ? width_cum_seq[ws + 1] : width_cum_seq[ws + 1] - 1;
              width_end = std::min(width_end, width_max);
              for (int64_t h = height_start; h <= height_end; ++h) {
                for (int64_t w = width_start; w <= width_end; ++w) {
                  const int64_t in_offset =
                      ((b * input_shape_[1] + h) * input_shape_[2] + w) *
                          output_shape_[3] +
                      c;
                  max = max > *(input_ptr + in_offset) ? max : *(input_ptr + in_offset);
                }
              }
              *(output_ptr + out_offset) = max;
            }
          }
        } 
      };
      CPUKernelUtils::ParallelFor(shard_fractional_max_pool, height_cum_len);
    }
  }
}

}//namespace kernel
}//namespace mindspore