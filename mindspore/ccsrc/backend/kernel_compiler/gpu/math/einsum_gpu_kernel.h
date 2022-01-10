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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_EINSUM_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_EINSUM_KERNEL_H_

#include <vector>
#include <string>
#include <unordered_map>
#include <functional>
#include <ctype.h>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/transpose_impl.cuh"
#include "backend/kernel_compiler/gpu/cuda_impl/einsum_impl.cuh"
#include "backend/kernel_compiler/gpu/math/einsum_helper.h"
namespace mindspore {
namespace kernel {

template <typename T>
class EinsumGpuKernel : public GpuKernel {
 public:
  EinsumGpuKernel() { ResetResource(); }
  ~EinsumGpuKernel() = default;
  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }
  // workspace[2] : res; workspace[1]:src workspace[2]: dst
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *src_ptr = GetDeviceAddress<T>(workspace, 0);
    T *dst_ptr = GetDeviceAddress<T>(workspace, 1);
    T *res_ptr = GetDeviceAddress<T>(workspace, 2);
    std::vector<void *> workspace_ptr_list(workspace.size());
    for (size_t idx = 0; idx < workspace.size(); ++idx) {
      workspace_ptr_list[idx] = GetDeviceAddress<void>(workspace, idx);
    }
    func_helper_.Init(workspace_ptr_list, type_id_);
    size_t size = 0;
    /////
    T *input_ptr = GetDeviceAddress<T>(inputs, 0);
    auto name = std::get<0>(single_op_[0][0]);
    auto inp_shape = std::get<1>(single_op_[0][0]);
    auto op_param = std::get<2>(single_op_[0][0]);
    func_helper_.SingleElementProcess(name, input_ptr, dst_ptr, inp_shape, op_param, stream_ptr);
    T *temp = src_ptr;
    src_ptr = dst_ptr;
    dst_ptr = temp;
    for (size_t idx = 1; idx < single_op_[0].size(); ++idx) {
      name = std::get<0>(single_op_[0][idx]);
      inp_shape = std::get<1>(single_op_[0][idx]);
      op_param = std::get<2>(single_op_[0][idx]);
      func_helper_.SingleElementProcess(name, src_ptr, dst_ptr, inp_shape, op_param, stream_ptr);
      temp = src_ptr;
      src_ptr = dst_ptr;
      dst_ptr = temp;
    }
    auto back_shape = std::get<3>(single_op_[0].back());
    size = sizeof(T);
    for (auto &v : back_shape) {
      size *= v;
    }
    CHECK_CUDA_RET_WITH_EXCEPT(
      kernel_node_,
      cudaMemcpyAsync(res_ptr, src_ptr, size, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
      "cudaMemcpyAsync input_shape failed");
    /////
    size_t count = 0;
    for (size_t idx = 1; idx < single_op_.size(); ++idx) {
      input_ptr = GetDeviceAddress<T>(inputs, idx);
      name = std::get<0>(single_op_[idx][0]);
      inp_shape = std::get<1>(single_op_[idx][0]);
      op_param = std::get<2>(single_op_[idx][0]);
      func_helper_.SingleElementProcess(name, input_ptr, dst_ptr, inp_shape, op_param, stream_ptr);
      temp = src_ptr;
      src_ptr = dst_ptr;
      dst_ptr = temp;
      for (size_t idx_op = 1; idx_op < single_op_[idx].size(); ++idx_op) {
        name = std::get<0>(single_op_[idx][idx_op]);
        inp_shape = std::get<1>(single_op_[idx][idx_op]);
        op_param = std::get<2>(single_op_[idx][idx_op]);
        func_helper_.SingleElementProcess(name, src_ptr, dst_ptr, inp_shape, op_param, stream_ptr);
        temp = src_ptr;
        src_ptr = dst_ptr;
        dst_ptr = temp;
      }

      name = std::get<0>(res_op_[count]);
      auto shape_a = std::get<1>(res_op_[count]);
      auto shape_b = std::get<2>(res_op_[count]);
      auto shape_c = std::get<3>(res_op_[count]);

      func_helper_.TwoElementProcess(name, res_ptr, src_ptr, dst_ptr, shape_a, shape_b, shape_c, stream_ptr);
      temp = res_ptr;
      res_ptr = dst_ptr;
      dst_ptr = temp;
      ++count;
      if (count >= res_op_.size()) {
        break;
      }

      name = std::get<0>(res_op_[count]);
      while (single_op_func_.count(name) != 0) {
        shape_a = std::get<1>(res_op_[count]);
        shape_b = std::get<2>(res_op_[count]);
        func_helper_.SingleElementProcess(name, res_ptr, dst_ptr, shape_a, shape_b, stream_ptr);
        temp = res_ptr;
        res_ptr = dst_ptr;
        dst_ptr = temp;
        ++count;
        if (count == res_op_.size()) {
          break;
        }
        name = std::get<0>(res_op_[count]);
      }
    }

    T *out_ptr = GetDeviceAddress<T>(outputs, 0);
    size = output_size_list_[0];
    CHECK_CUDA_RET_WITH_EXCEPT(
      kernel_node_,
      cudaMemcpyAsync(out_ptr, res_ptr, size, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                      "cudaMemcpyAsync input_shape failed");
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    kernel_node_ = kernel_node;
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num < 1) {
      MS_LOG(ERROR) << "Input number can not be less than 1!";
      return false;
    }
    auto node_name = AnfAlgo::GetCNodeName(kernel_node);
    type_id_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
    for (size_t idx = 0; idx < input_num; ++idx) {
      TypeId cur_type_id = AnfAlgo::GetInputDeviceDataType(kernel_node, idx);
      if (cur_type_id != type_id_) {
        MS_LOG(EXCEPTION) << "input  types are not the same in " << node_name;
      }
      std::vector<size_t> in_shape = AnfAlgo::GetInputDeviceShape(kernel_node, idx);
      input_shapes_.push_back(in_shape);
    }
    std::string equation = GetAttr<std::string>(kernel_node, "equation");
    bool flag = func_helper_.Preprocess(equation, input_shapes_, out_shape_, single_op_, res_op_);
    if (!flag) {
      return false;
    }
    InitSizeLists();
    return true;
  }

  void ResetResource() noexcept override {
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();

    input_shapes_.clear();
    out_shape_.clear();
    single_op_.clear();
    res_op_.clear();
  }

 protected:
  void InitSizeLists() override {
    size_t work_size = 0;
    size_t size = sizeof(T);
    size_t shape_size = 0;
    for (auto &shape : input_shapes_) {
      size = sizeof(T);
      for (auto &dim : shape) {
        size *= dim;
      }
      work_size = work_size > size ? work_size : size;
      shape_size = shape.size() > shape_size ? shape.size() : shape_size;
      input_size_list_.emplace_back(size);
    }
    // if (T == float16) { reduce_sum_work_size = size * 2; } else { reduce_sum_work_size = size; }
    size_t mul_val = (type_id_ == kNumberTypeFloat16) ? 2 : 1;
    size_t reduce_sum_wrok_size = 0;
    for (auto &op_vec : single_op_) {
      for (auto &cur_op : op_vec) {
        auto name = std::get<0>(cur_op);
        auto shape = std::get<1>(cur_op);
        size = sizeof(T);
        for (auto &dim : shape) {
          size *= dim;
        }
        if (name == "ReduceSum") {
          reduce_sum_wrok_size = reduce_sum_wrok_size > size * mul_val ? reduce_sum_wrok_size : size * mul_val;
        }
        work_size = work_size > size ? work_size : size;
        shape_size = shape.size() > shape_size ? shape.size() : shape_size;
      }
    }
    for (auto &op_info : res_op_) {
      auto name = std::get<0>(op_info);
      auto shape = std::get<3>(op_info);
      size = sizeof(T);
      for (auto &dim : shape) {
        size *= dim;
      }
      if (name == "ReduceSum") {
        reduce_sum_wrok_size = reduce_sum_wrok_size > size * mul_val ? reduce_sum_wrok_size : size * mul_val;
      }
      work_size = work_size > size ? work_size : size;
      shape_size = shape.size() > shape_size ? shape.size() : shape_size;
    }
    workspace_size_list_.emplace_back(work_size);
    workspace_size_list_.emplace_back(work_size);
    workspace_size_list_.emplace_back(work_size);
    if (reduce_sum_wrok_size > 0) {
      workspace_size_list_.emplace_back(reduce_sum_wrok_size);
    }
    workspace_size_list_.emplace_back(shape_size * sizeof(size_t));
    workspace_size_list_.emplace_back(shape_size * sizeof(size_t));
    workspace_size_list_.emplace_back(shape_size * sizeof(size_t));
    size_t output_size = sizeof(T);
    for (size_t idx = 0; idx < out_shape_.size(); ++idx) {
      output_size *= out_shape_[idx];
    }
    output_size_list_.push_back(output_size);
  }

 private:
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
  EinsumHelper<T> func_helper_;
	TypeId type_id_;
  std::vector<std::vector<size_t>> input_shapes_;
  std::vector<size_t> out_shape_;
  std::vector<std::vector<OpStruct>> single_op_;
  std::vector<OpStruct> res_op_;
  std::set<std::string> single_op_func_ = {"ReduceSum", "Diagonal", "Transpose"};
  std::set<std::string> two_op_func_ = {"Mul", "Dot", "Bmm"};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_EINSUM_KERNEL_H_
