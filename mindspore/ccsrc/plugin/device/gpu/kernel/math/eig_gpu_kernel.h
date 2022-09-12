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
template <typename T>
class EigGpuKernelMod : public NativeGpuKernelMod {
 public:
  EigGpuKernelMod(): is_null_input_(false) {}
  ~EigGpuKernelMod() = default;
  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) {
    auto input_x = inputs.at(kIndex0);
    auto kernel_name = base_operator->name();
    dtype_ = input_x->GetDtype();
    ShapeVector x_shape = input_x->GetShapeVector();
    cusolver_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
    is_null_input_ = CHECK_SHAPE_NULL(x_shape, kernel_name, "input");
    if (is_null_input_) {
      InitSizeLists();
      return true;
    }
    if (x_shape.size() != kShape2dDims) {
      MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name << "', a should be 2D, but got [" << x_shape.size()
                        << "] dimensions.";
    }
    if (x_shape[0] != x_shape[1]) {
      MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name
                        << "', a should be a squre matrix like [N X N], but got [" << x_shape[0] << " X "
                        << x_shape[1] << "].";
    }
    m_ = LongToSizeClipNeg(x_shape[0]);
    InitSizeLists();
    return true;
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    CHECK_CUSOLVER_RET_WITH_ERROR(cusolverDnSetStream(cusolver_handle_, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "CusolverDnSetStream failed");
    // Matrix x, input or output(eigenvector)
    auto inout_x_addr = GetDeviceAddress<T>(inputs, kDim0);
    uplo_ = CUBLAS_FILL_MODE_LOWER;
    auto output_addr = GetDeviceAddress<T>(outputs, kDim0);    // output eigenvalues
    auto output_v_addr = GetDeviceAddress<T>(outputs, kDim1);  // output eigenvector
    int *devInfo = GetDeviceAddress<int>(workspace, kDim0);
    auto w_v_addr = GetDeviceAddress<T>(workspace, kDim1);  // temp eigenvector before transpose
    CHECK_CUSOLVER_RET_WITH_ERROR(cudaMemcpyAsync(w_v_addr, inout_x_addr, m_ * m_ * sizeof(T), cudaMemcpyDeviceToDevice,
                                                  reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy to input matrix failed");
    size_t lda_ = m_;
    int lwork = 0;
    if constexpr (std::is_same_v<T, float>) {
      cusolverDnSsyevd_bufferSize(cusolver_handle_, jobz_, uplo_, m_, inout_x_addr, lda_, output_addr, &lwork);
    } else if constexpr (std::is_same_v<T, double>) {
      cusolverDnDsyevd_bufferSize(cusolver_handle_, jobz_, uplo_, m_, inout_x_addr, lda_, output_addr, &lwork);
    }
    void *d_work = device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork);
    if constexpr (std::is_same_v<T, float>) {
      cusolverDnSsyevd(cusolver_handle_, jobz_, uplo_, m_, w_v_addr, lda_, output_addr, reinterpret_cast<T *>(d_work),
                       lwork, devInfo);
    } else if constexpr (std::is_same_v<T, double>) {
      cusolverDnDsyevd(cusolver_handle_, jobz_, uplo_, m_, w_v_addr, lda_, output_addr, reinterpret_cast<T *>(d_work),
                       lwork, devInfo);
    }
    size_t input_shape[kShape2dDims] = {m_, m_};
    size_t input_axis[kShape2dDims] = {1, 0};
    size_t *dev_input_shape = GetDeviceAddress<size_t>(workspace, kDim2);
    size_t *dev_input_axis = GetDeviceAddress<size_t>(workspace, kDim3);
    cudaMemcpyAsync(dev_input_shape, input_shape, kShape2dDims * sizeof(size_t), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr));
    cudaMemcpyAsync(dev_input_axis, input_axis, kShape2dDims * sizeof(size_t), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr));
    CalTranspose(m_ * m_, w_v_addr, dev_input_shape, dev_input_axis, kShape2dDims, output_v_addr,
                 reinterpret_cast<cudaStream_t>(stream_ptr));
    device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(d_work);
    int info_gpu = 0;
    CHECK_CUSOLVER_RET_WITH_ERROR(cudaMemcpyAsync(&info_gpu, devInfo, sizeof(int), cudaMemcpyDeviceToHost,
                                                  reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy to device result failed");
    if (info_gpu != 0) {
      MS_LOG_EXCEPTION << kernel_name_ << " launch gpu kernel fail for dtype:" << dtype_;
    }
    return true;
  }

  bool Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override ;
  std::vector<KernelAttr> GetOpSupport() override;
  // 下面两种方法选择实现，根据上述，如果所需实现的算子为动态shape算子，需要实现如下两个方法，如果是普通算子，则不需要实现。
  void Wait() override {
    // Wait方法，作用为等待Launch方法运行结束。由于动态shape算子的输出shape与输出tensor的值有关，因此需要等待Launch方法运行结束，从而可以在device端获取到输
    // 出的值。
  }
  std::vector<KernelTensorPtr> GetOutputs() override ;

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
  cublasFillMode_t uplo_ = CUBLAS_FILL_MODE_LOWER;
  bool is_null_input_;
};
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Eig, EigGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIG_GPU_KERNEL_H_
