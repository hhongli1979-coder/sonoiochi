#ifndef MINDSPORE_CCSRC_KERNEL_GPU_NN_ADAMAX_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_KERNEL_GPU_NN_ADAMAX_GPU_KERNEL_H_

#include <vector>
#include "kernel/gpu/gpu_kernel.h"
#include "kernel/gpu/gpu_kernel_factory.h"
#include "kernel/gpu/cuda_impl/adamax_impl.cuh"
namespace mindspore {
namespace kernel {
template <typename T>
class AdamaxGpuKernel : public GpuKernel {
public:
  AdamaxGpuKernel()
      : variable_size_(0), accumulation1_size_(0), accumulation2_size_(0), learning_rate_size_(0), beta1_size_(0), beta2_size_(0), gradient_size_(0), step_size_(0) {}
  ~AdamaxGpuKernel() override = default;
  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
              uintptr_t stream_ptr) override {
    T *variable = GetDeviceAddress<T>(inputs, 0);
    T *accumulation1 = GetDeviceAddress<T>(inputs, 1);
    T *accumulation2 = GetDeviceAddress<T>(inputs, 2);
    T *learning_rate = GetDeviceAddress<T>(inputs, 3);
    T *beta1    = GetDeviceAddress<T>(inputs, 4);
    T *beta2    = GetDeviceAddress<T>(inputs, 5);
    T *gradient = GetDeviceAddress<T>(inputs, 6);
    T *step     = GetDeviceAddress<T>(inputs, 7);
   
    AdamaxUpdateVariable(inputs[0]->size / sizeof(T), variable, accumulation1, accumulation2, learning_rate, beta1, beta2, gradient, step,
                           reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 8) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but momentum needs 8 inputs.";
      return false;
    }

    variable_size_ = sizeof(T);
    accumulation1_size_ = sizeof(T);
    accumulation2_size_ = sizeof(T);
    learning_rate_size_ = sizeof(T);
    beta1_size_ = sizeof(T);
    beta2_size_ = sizeof(T);
    gradient_size_ = sizeof(T);
    step_size_ = sizeof(T);
   
    auto variable_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    for (size_t i = 0; i < variable_shape.size(); i++) {
      variable_size_ *= variable_shape[i];
    }
    auto accumulation1_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    for (size_t i = 0; i < accumulation1_shape.size(); i++) {
      accumulation1_size_ *= accumulation1_shape[i];
    }
    auto accumulation2_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 2);
    for (size_t i = 0; i < accumulation2_shape.size(); i++) {
      accumulation2_size_ *= accumulation2_shape[i];
    }
    auto gradient_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 3);
    for (size_t i = 0; i < gradient_shape.size(); i++) {
      gradient_size_ *= gradient_shape[i];
    }
    InitSizeLists();
    return true;
  }

protected:
  void InitSizeLists() override {
    input_size_list_.push_back(variable_size_);
    input_size_list_.push_back(accumulation1_size_);
    input_size_list_.push_back(accumulation2_size_);
    input_size_list_.push_back(learning_rate_size_);
    input_size_list_.push_back(beta1_size_);
    input_size_list_.push_back(beta2_size_);
    input_size_list_.push_back(gradient_size_);
    input_size_list_.push_back(step_size_);
    output_size_list_.push_back(0);
  }

private:
  size_t variable_size_;
  size_t accumulation1_size_;
  size_t accumulation2_size_;
  size_t learning_rate_size_;
  size_t beta1_size_;
  size_t beta2_size_;
  size_t gradient_size_;
  size_t step_size_;
 
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_KERNEL_GPU_NN_ADAMAX_GPU_KERNEL_H_