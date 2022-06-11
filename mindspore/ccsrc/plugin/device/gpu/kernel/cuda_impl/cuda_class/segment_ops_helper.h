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
    constexpr size_t INPUT_NUM = 2;  // inputs 1 or 2
    constexpr size_t OUTPUT_NUM = 1;
    int inp_flag = CalShapesSizeInBytes<T>(input_shapes, INPUT_NUM, kernel_name_, "input_shapes", &input_size_list_);
    if (inp_flag != 0) {
      return inp_flag;
    }
    input_shape_ = input_shapes[0];
    int out_flag = CalShapesSizeInBytes<T>(output_shapes, OUTPUT_NUM, kernel_name_, "output_shapes", &output_size_list_);
    if (out_flag != 0) {
      return out_flag;
    }
    is_null_input_ = (inp_flag == 1);
    
    return 0;
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }
    // error here: SegmentXxx<typename DataType, typename IndexType>, where to put the second type
    // static std::map<SegmentOpsOptype, std::function<void(const size_t, const T *, T *, const uint32_t, cudaStream_t)>>
    //   func_map = {{SEGMENT_OP_MAX, SegmentMax<T>}, {SEGMENT_OP_MIN, SegmentMin<T>}, {SEGMENT_OP_MEAN, SegmentMean<T>},
    //               {SEGMENT_OP_SUM, SegmentSum<T>}, {SEGMENT_OP_PROD, SegmentProd<T>}};
    // function match the func defined in xxx.cuh
    static std::map<SegmentOpsOptype, 
           std::function<void(const T *, const S *, T *, size_t, size_t, size_t, const uint32_t, cudaStream_t)>> func_map = {
      {SEGMENT_OP_MAX, SegmentMax<T,S>}, {SEGMENT_OP_MIN, SegmentMin<T,S>}, {SEGMENT_OP_MEAN, SegmentMean<T,S>},
      {SEGMENT_OP_SUM, SegmentSum<T,S>}, {SEGMENT_OP_PROD, SegmentProd<T,S>}};
    auto iter = func_map.find(Segment_ops_op_type_);
    if (iter != func_map.end()) {
      T *input_addr;
      S *seg;
      T *output_addr;
      size_t outer_size = 1;
      for (int64_t i = axis_ - 1; i >= 0; i--) {
        outer_size *= input_shape_[i];
      }
      size_t inner_size = 1;
      for (int64_t i = axis_ + 1; i < static_cast<int64_t>(input_shape_.size()); i++) {
        inner_size *= input_shape_[i];
      }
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
                   outer_size, inner_size, input_size_list_[1] / sizeof(T), 
                   device_id_, reinterpret_cast<cudaStream_t>(cuda_stream));
    } else {
      MS_LOG(ERROR) << "For 'SegmentOpsOp', only support these types: " << kernel::Map2Str(kSegmentOpsOpTypeMap)
                    << " currently, but got " << kernel_name_;
      return -1;
    }
    return 0;
  }

 private:
  SegmentOpsOptype Segment_ops_op_type_;
  int64_t axis_;
  std::vector<int64_t> input_shape_;
  bool is_null_input_;
};
}  // namespace cukernel
}  // namespace mindspore 
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_SEGMENT_OPS_HELPER_H_