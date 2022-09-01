#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIG_GPU_KERNEL_H
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIG_GPU_KERNEL_H
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <vector>
#include <complex>
#include <algorithm>
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/triangle_matrix_copy_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "include/common/utils/convert_utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/transpose_impl.cuh"
namespace mindspore {
namespace kernel {
template <typename T>;
class EigGpuKernelMod : public NativeGpuKernelMod {
 public:
  EigGpuKernelMod() { ResetResource();  }
  ~EigGpuKernelMod() = default;
 bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs)  {
    auto input_x=inputs.at(kIndex0);
    auto kernel_name=base_operator->name();
    dtype_=input_x->GetDtype();
    ShapeVector x_shape=input_x->GetShapeVector();
    cusolver_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
    is_null_input_ = CHECK_SHAPE_NULL(x_shape, kernel_name, "input");
    if (is_null_input_) {
      InitSizeLists();
      return true;
    }
    if(x_shape.size() != kShape2dDims){
        MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name << "', a should be 2D, but got [" << x_shape.size()
                            << "] dimensions.";
    }
    if(x_shape[kdim0]!=x_shape[kdim1]){
        MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name
                            << "', a should be a squre matrix like [N X N], but got [" <<x_shape[kdim0]<< " X "
                            << x_shape[kdim1] << "].";
    }
    m_ = LongToSizeClipNeg(x_shape[kdim0]);
    InitSizeLists();
    return true;
}
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {

  }

 
  bool Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override {
     }
  std::vector<KernelAttr> GetOpSupport() override; {
  }
   // 下面两种方法选择实现，根据上述，如果所需实现的算子为动态shape算子，需要实现如下两个方法，如果是普通算子，则不需要实现。
  void Wait() override {
    // Wait方法，作用为等待Launch方法运行结束。由于动态shape算子的输出shape与输出tensor的值有关，因此需要等待Launch方法运行结束，从而可以在device端获取到输 
    // 出的值。
  }
  std::vector<KernelTensorPtr> GetOutputs()override {
      // GetOutputs方法，作用为根据输出tensor的值，
  }
  protected:
  void InitSizeLists() override {
    // In/out matrix, eigenvector
    input_size_list_.push_back(m_ * m_ * sizeof(T));
    // Eigenvalues
    output_size_list_.push_back(m_ * sizeof(T));
    // Eigenvector 
     output_size_list_.push_back(m_ * m_ * sizeof(T)); 
     workspace_size_list_.push_back(sizeof(int));
     workspace_size_list_.push_back(m_ * m_ * sizeof(T));
     // Transpose scalar workspace
    workspace_size_list_.push_back(kShape2dDims * sizeof(size_t));
    workspace_size_list_.push_back(kShape2dDims * sizeof(size_t));
  }
  size_t m_{1};
  TypeId dtype_{kNumberTypeFloat32};
  cusolverEigMode_t jobz_ = CUSOLVER_EIG_MODE_VECTOR;
  cusolverDnHandle_t cusolver_handle_{nullptr};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_SVD_GPU_KERNEL_H_
