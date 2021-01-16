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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BIAS_ADD_GRAD_GPU_KENEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BIAS_ADD_GRAD_GPU_KENEL_H_

#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <vector>
#include <string>
#include <algorithm>
#include <memory>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/kernel_constants.h"
#include "backend/kernel_compiler/gpu/cuda_impl/bias_add_grad_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class BiasAddGradGpuKernel : public GpuKernel {
 public:
  BiasAddGradGpuKernel()
      : same_dims_(true),
        use_cudnn_(false),
        // use_cudnn_(true),
        dy_num_(1),
        db_num_(1),
        bias_size_(0),
        cudnn_handle_(nullptr),
        cudnn_data_type_(CUDNN_DATA_FLOAT),
        dy_desc_(nullptr),
        db_desc_(nullptr),
        op_desc_(nullptr) {}
  ~BiasAddGradGpuKernel() override { DestroyResource(); }

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    
    cudaEvent_t start1;  
    cudaEventCreate(&start1);  
    cudaEvent_t stop1;  
    cudaEventCreate(&stop1);  
    cudaEventRecord(start1,  reinterpret_cast<cudaStream_t>(stream_ptr)); 
    
    T *dy_addr = GetDeviceAddress<T>(inputs, 0);
    T *db_addr = GetDeviceAddress<T>(outputs, 0);

    if (same_dims_) {
      CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                                 cudaMemcpyAsync(db_addr, dy_addr, output_size_list_[0], cudaMemcpyDeviceToDevice,
                                                 reinterpret_cast<cudaStream_t>(stream_ptr)),
                                 "cudaMemcpyAsync failed.");
      std::cout << "same_dims_: " << std::endl;
    } else {
      if(use_cudnn_) {  //shared memory not satisfied or num_dim > 4
        std::cout << "use_cudnn_: " << std::endl;
        T *indices_addr = GetDeviceAddress<T>(workspace, 0);
        T *workspace_addr = GetDeviceAddress<T>(workspace, 1);
        const float alpha = 1;
        const float beta = 0;
        CHECK_CUDNN_RET_WITH_EXCEPT(
          kernel_node_,
          cudnnReduceTensor(cudnn_handle_, op_desc_, indices_addr, workspace_size_list_[0], workspace_addr,
                            workspace_size_list_[1], &alpha, dy_desc_, dy_addr, &beta, db_desc_, db_addr),
          "cudnnReduceTensor failed");
          std::cout << "cudnnReduceTensor: " << std::endl;
      } else {  //use own implementation which is more efficient but cannot process num_dim > 4 
        
        std::cout << "use_shared_: " << std::endl;
        if(data_format_ == kOpFormat_NCHW) {
          CalBiasAddGradNCHW(dy_num_, bias_size_,  SizeToInt(dy_shape_[2]), SizeToInt(dy_shape_[3]), dy_addr, 
                             db_addr, reinterpret_cast<cudaStream_t>(stream_ptr));
        } else {
          CalBiasAddGradNHWC(dy_num_, bias_size_, dy_addr, db_addr, 
                             reinterpret_cast<cudaStream_t>(stream_ptr));
        }
      }
    }

    cudaEventRecord(stop1,  reinterpret_cast<cudaStream_t>(stream_ptr));  
    cudaEventSynchronize(stop1);  
    float msecTotal1 = 0.0f;  
    cudaEventElapsedTime(&msecTotal1, start1, stop1);
    std::cout << "CalBiasAddGrad time(ms) :" << msecTotal1 << std::endl;
    
    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    kernel_node_ = kernel_node;
    auto dy_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    num_dims_ = dy_shape.size();
    if (num_dims_ < 2) {
      MS_LOG(EXCEPTION) << "input dims must be at least 2, but got " << num_dims_;
    }
    //own implementation can process num_dims_ <= 4
    if (num_dims_ > 4) {
      use_cudnn_ = true;
    }

    std::string format = GetAttr<std::string>(kernel_node, "data_format");
    string::size_type pos = format.find("C");
    if (pos == std::string::npos || pos >= num_dims_) {
      MS_LOG(EXCEPTION) << "format '" << format << "' invalid";
    }
    std::cout << "pos: " << pos << std::endl;
    std::cout << "biasaddgrad format: " << format << std::endl;
    
    bias_size_ = dy_shape[pos];

    auto num_dims_fix = std::max(num_dims_, 4UL);
    for (size_t i = 0; i < num_dims_fix; i++) {
      dy_shape_.push_back( (i < num_dims_) ? dy_shape[i] : 1);
      db_shape_.push_back( (i == pos) ? dy_shape[i] : 1);
      if (dy_shape_[i] != db_shape_[i]) {
        same_dims_ = false;
      }
    }
    dy_num_ = 1;
    db_num_ = 1;
    for(size_t i = 0; i < dy_shape_.size(); i++){
      dy_num_ *= dy_shape_[i];
    }
    for(size_t i = 0; i < db_shape_.size(); i++){
      db_num_ *= db_shape_[i];
    }

    data_format_ = AnfAlgo::GetInputFormat(kernel_node, 0);
    std::cout << "biasaddgrad dformat: " << data_format_ << std::endl;

    if(data_format_ == kOpFormat_NHWC){
      size_t required_sharedmem_size = bias_size_ * sizeof(float);
      if (required_sharedmem_size > SHARED_MEM_PER_BLOCK) {
        use_cudnn_ = true;
        MS_LOG(INFO) << "CUDA shared memory not enough, do bias_add_grad with cudnn...";
      }
    }

    InitResource();
    InitSizeLists();
    
    return true;
  }

  void DestroyResource() noexcept override {
    if(use_cudnn_) {
      CHECK_CUDNN_RET_WITH_EXCEPT(kernel_node_, cudnnDestroyReduceTensorDescriptor(op_desc_),
                                  "cudnnDestroyReduceTensorDescriptor failed");
      CHECK_CUDNN_RET_WITH_ERROR(kernel_node_, cudnnDestroyTensorDescriptor(db_desc_),
                                 "cudnnDestroyTensorDescriptor failed");
      CHECK_CUDNN_RET_WITH_ERROR(kernel_node_, cudnnDestroyTensorDescriptor(dy_desc_),
                                 "cudnnDestroyOpTensorDescriptor failed");
    }
  }

 protected:
  void InitResource() override {
    if(use_cudnn_) {
      cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
      CHECK_CUDNN_RET_WITH_EXCEPT(kernel_node_, cudnnCreateTensorDescriptor(&dy_desc_),
                                  "cudnnCreateTensorDescriptor failed");
      CHECK_CUDNN_RET_WITH_EXCEPT(kernel_node_, cudnnCreateTensorDescriptor(&db_desc_),
                                  "cudnnCreateTensorDescriptor failed");
      CHECK_CUDNN_RET_WITH_EXCEPT(kernel_node_, cudnnCreateReduceTensorDescriptor(&op_desc_),
                                  "cudnnCreateOpTensorDescriptor failed");
      
      cudnn_data_type_ = GetCudnnDataType(TypeIdLabel(AnfAlgo::GetInputDeviceDataType(kernel_node_, 0)));
      // Expand to 4 dims for cudnnSetTensorNdDescriptorEx.
      auto cudnn_dims = std::max(num_dims_, 4UL);
      std::unique_ptr<int[]> dy_dims = std::make_unique<int[]>(cudnn_dims);
      std::unique_ptr<int[]> db_dims = std::make_unique<int[]>(cudnn_dims);
      for (size_t i = 0; i < cudnn_dims; i++) {
        dy_dims[i] = SizeToInt(dy_shape_[i]);
        db_dims[i] = SizeToInt(db_shape_[i]);
      }
      auto input_device_format = AnfAlgo::GetInputFormat(kernel_node_, 0);
      auto cudnn_cal_format = (input_device_format == kOpFormat_NHWC) ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
      CHECK_CUDNN_RET_WITH_EXCEPT(
        kernel_node_,
        cudnnSetTensorNdDescriptorEx(dy_desc_, cudnn_cal_format, cudnn_data_type_, SizeToInt(cudnn_dims), dy_dims.get()),
        "cudnnSetTensorNdDescriptor failed");
      CHECK_CUDNN_RET_WITH_EXCEPT(
        kernel_node_,
        cudnnSetTensorNdDescriptorEx(db_desc_, cudnn_cal_format, cudnn_data_type_, SizeToInt(cudnn_dims), db_dims.get()),
        "cudnnSetTensorNdDescriptor failed");
      CHECK_CUDNN_RET_WITH_EXCEPT(
        kernel_node_,
        cudnnSetReduceTensorDescriptor(op_desc_, CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN,
                                       CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES),
        "cudnnSetReduceTensorDescriptor failed");
    }
  }
  void InitSizeLists() override {
    if(use_cudnn_) {
      size_t dy_size, db_size;
      CHECK_CUDNN_RET_WITH_EXCEPT(kernel_node_, cudnnGetTensorSizeInBytes(dy_desc_, &dy_size),
                                  "cudnnGetTensorSizeInBytes failed");
      CHECK_CUDNN_RET_WITH_EXCEPT(kernel_node_, cudnnGetTensorSizeInBytes(db_desc_, &db_size),
                                  "cudnnGetTensorSizeInBytes failed");
      input_size_list_.push_back(dy_size);
      output_size_list_.push_back(db_size);
      std::cout << "cudnn dy_size:" << dy_size << std::endl;
      std::cout << "cudnn db_size:" << db_size << std::endl;
      size_t indices_size, workspace_size;
      CHECK_CUDNN_RET_WITH_EXCEPT(
        kernel_node_, cudnnGetReductionIndicesSize(cudnn_handle_, op_desc_, dy_desc_, db_desc_, &indices_size),
        "cudnnGetReductionIndicesSize failed")
      CHECK_CUDNN_RET_WITH_EXCEPT(
        kernel_node_, cudnnGetReductionWorkspaceSize(cudnn_handle_, op_desc_, dy_desc_, db_desc_, &workspace_size),
        "cudnnGetReductionWorkspaceSize failed")
      workspace_size_list_.push_back(indices_size);
      workspace_size_list_.push_back(workspace_size);
    } else { 
      input_size_list_.push_back(dy_num_ * sizeof(T));
      output_size_list_.push_back(db_num_ * sizeof(T));
    }
  }

 private:
  bool same_dims_;
  bool use_cudnn_; 
  size_t dy_num_; //for own implementation
  size_t db_num_;
  size_t num_dims_;
  size_t bias_size_; //for own implementation
  std::vector<size_t> dy_shape_;  //for own implementation
  std::vector<size_t> db_shape_;  //for own implementation
  std::string data_format_ = kOpFormat_NCHW; 
  
  //for cudnn implementation
  cudnnHandle_t cudnn_handle_;  
  cudnnDataType_t cudnn_data_type_;
  cudnnTensorDescriptor_t dy_desc_;
  cudnnTensorDescriptor_t db_desc_;
  cudnnReduceTensorDescriptor_t op_desc_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BIAS_ADD_GRAD_GPU_KENEL_H_
