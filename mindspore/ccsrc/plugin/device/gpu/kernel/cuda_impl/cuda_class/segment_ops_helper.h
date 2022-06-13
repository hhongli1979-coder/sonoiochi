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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_SEGMENT_OPS_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_SEGMENT_OPS_HELPER_H_

#include <map>
#include <string>
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/segment_max_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/segment_min_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/segment_mean_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/segment_sum_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/segment_prod_impl.cuh"

namespace mindspore {
namespace cukernel {
enum SegmentOpsOptype {
  SEGMENT_OP_MAX = 0,
  SEGMENT_OP_MIN = 1,
  SEGMENT_OP_MEAN = 2,
  SEGMENT_OP_SUM = 3,
  SEGMENT_OP_PROD = 4,
  SEGMENT_OP_INVALID_TYPE = 5
};

static const std::map<std::string, SegmentOpsOptype> kSegmentOpsOpTypeMap = {
  {"Segment_max", SEGMENT_OP_MAX}, 
  {"Segment_min", SEGMENT_OP_MIN}, 
  {"Segment_mean", SEGMENT_OP_MEAN}, 
  {"Segment_sum", SEGMENT_OP_SUM},
  {"Segment_prod", SEGMENT_OP_PROD}};

template <typename T, typename S>
class SegmentOpsHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit SegmentOpsHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    is_null_input_ = false;
    Segment_ops_op_type_ = SEGMENT_OP_INVALID_TYPE;
  }

  virtual ~SegmentOpsHelperGpuKernel() = default;
  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    ResetResource();
    auto iter = kSegmentOpsOpTypeMap.find(kernel_name_);
    if (iter == kSegmentOpsOpTypeMap.end()) {
      MS_LOG(ERROR) << "For 'SegmentOpsOp', only support these types: " << kernel::Map2Str(kSegmentOpsOpTypeMap)
                    << " currently, but got " << kernel_name_;
      return -1;
    }
    Segment_ops_op_type_ = iter->second;
    constexpr size_t INPUT_NUM = 1;  // inputs 1 or 2
    constexpr size_t OUTPUT_NUM = 1;    
    auto input_shape_ = input_shapes[0];
    auto segment_ids_shape_ = input_shapes[1];
    auto output_shape_ = output_shapes[0];
    int inp_flag = CalShapesSizeInBytes<T>(input_shape_, INPUT_NUM, kernel_name_, "input_shape", &input_size_list_[0]);
    if (inp_flag != 0) {
      return inp_flag;
    }
    int seg_flag = CalShapesSizeInBytes<T>(segment_ids_shape_, INPUT_NUM, kernel_name_, "segment_ids_shape", &input_size_list_[1]);
    if (seg_flag != 0) {
      return seg_flag;
    }
    int out_flag = CalShapesSizeInBytes<T>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes", &output_size_list_);
    if (out_flag != 0) {
      return out_flag;
    }    
    is_null_input_ = (inp_flag == 1) || (seg_flag == 1) || (out_flag == 1);
    return 0;
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }
    static std::map<SegmentOpsOptype, 
           std::function<void(const T *, const S *, T *, size_t, size_t, size_t, const uint32_t, cudaStream_t)>> func_map = {
      {SEGMENT_OP_MAX, SegmentMax<T,S>}, {SEGMENT_OP_MIN, SegmentMin<T,S>}, {SEGMENT_OP_MEAN, SegmentMean<T,S>},
      {SEGMENT_OP_SUM, SegmentSum<T,S>}, {SEGMENT_OP_PROD, SegmentProd<T,S>}};
    auto iter = func_map.find(Segment_ops_op_type_);
    if (iter != func_map.end()) {      
      if (is_null_input_) {
        // InitSizeLists();
        return 0;
      }
      if (output_shapes.size() < 1) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name << "', the dimension of output cannot be less than 1, but got "
                          << output_shapes.size();
      }
      num_segments_ = output_shapes[0];
      input_size_ = 1;
      for (size_t i = 0; i < input_shapes.size(); i++) {
        input_size_ *= input_shapes[i];
      }
      segment_ids_size_ = 1;
      for (size_t i = 0; i < segment_ids_shapes.size(); i++) {
        segment_ids_size_ *= segment_ids_shapes[i];
      }
      output_size_ = 1;
      for (size_t i = 0; i < output_shapes.size(); i++) {
        output_size_ *= output_shapes[i];
      }
      outer_size_ = input_shapes[0];
      inner_size_ = 1;
      for (size_t i = 1; i < input_shapes.size(); i++) {
        inner_size_ *= input_shapes[i];
      }

      T *input_addr;
      S *seg;
      T *output_addr;
      int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_addr);
      if (flag != 0) {
        return flag;
      }
      flag = GetDeviceAddress<S>(work_ptrs, 0, kernel_name_, &seg);
      if (flag != 0) {
        return flag;
      }
      flag = GetDeviceAddress<T>(output_ptrs, 0, kernel_name_, &output_addr);
      if (flag != 0) {
        return flag;
      }
      iter->second(input_addr, seg, output_addr, 
                   outer_size_, inner_size_, segment_size_, 
                   device_id_, reinterpret_cast<cudaStream_t>(cuda_stream));
    } else {
      MS_LOG(ERROR) << "For 'SegmentOpsOp', only support these types: " << kernel::Map2Str(kSegmentOpsOpTypeMap)
                    << " currently, but got " << kernel_name_;
      return -1;
    }
    return 0;
  }

  void ResetResource() noexcept override {
    num_segments_ = 1;
    inner_size_ = 1;
    outer_size_ = 1;
    input_size_ = 1;
    segment_ids_size_ = 1;
    output_size_ = 1;
    is_null_input_ = false;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
    }

protected:
  void InitSizeLists() override {
    input_size_list_.push_back(input_size_ * sizeof(T));
    input_size_list_.push_back(segment_ids_size_ * sizeof(S));
    output_size_list_.push_back(output_size_ * sizeof(T));
  }

private:
  SegmentOpsOptype Segment_ops_op_type_;
  int64_t num_segments_;
  size_t inner_size_;
  size_t outer_size_;
  size_t input_size_;
  size_t segment_ids_size_;
  size_t output_size_;
  bool is_null_input_;
};
}  // namespace cukernel
}  // namespace mindspore 
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_SEGMENT_OPS_HELPER_H_