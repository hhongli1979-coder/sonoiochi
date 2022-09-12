#include "plugin/device/gpu/kernel/math/eig_gpu_kernel.h"

namespace mindspore {
namespace kernel {
static constexpr size_t INPUT_NUM = 1;
static constexpr size_t OUTPUT_NUM = 2;
bool EigGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                           const std::vector<KernelTensorPtr> &outputs) {
  auto input_x = inputs.at(kIndex0);
  auto kernel_name = base_operator->name();
  dtype_ = input_x->GetDtype();

  cusolver_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();

  auto iter = func_map_.find(dtype_);
  if (iter == func_map_.end()) {
    MS_LOG(ERROR) << "Eig only support tensor with data type float32, "
                     "float64, but got typeid:"
                  << dtype_;
    return false;
  }
  kernel_func_ = iter->second;
  return true;
}
bool EigGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs,
                             const std::map<uint32_t, tensor::TensorPtr> &others) {
  auto kernel_name = base_operator->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), INPUT_NUM, kernel_name);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), OUTPUT_NUM, kernel_name);
  ResetResource();
  int ret = NativeGpuKernelMod::Resize(base_operator, inputs, outputs);
  if (ret != 0) {
    return ret;
  }
  ShapeVector x_shape = inputs[kIndex0]->GetShapeVector();                   
  is_null_input_ = CHECK_SHAPE_NULL(x_shape, kernel_name, "input");  
  if (is_null_input_) {
    InitSizeLists();
    return true;
  }
  if (x_shape.size() != kShape2dDims) {  
    MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name << "', a should be 2D, but got [" << x_shape.size()
                      << "] dimensions.";
  }
  if (x_shape[kDim0] != x_shape[kDim1]) {  
    MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name
                      << "', a should be a squre matrix like [N X N], but got [" << x_shape[kDim0] << " X " << x_shape[kDim1]
                      << "].";
  }
  m_ = LongToSizeClipNeg(x_shape[kDim0]);  
  InitSizeLists();     
  return KRET_OK;                
}
bool EigGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                             const std::vector<AddressPtr> &outputs, void *stream_ptr) {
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
    auto kernel_name = base_operator->name();
    MS_LOG_EXCEPTION << kernel_name << " launch gpu kernel fail for dtype:" << dtype_;
  }
  return true;
}


std::vector<KernelAttr> EigGpuKernelMod::support_ops_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32)},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64)},
};
std::vector<KernelAttr> EigGpuKernelMod::GetOpSupport() { return support_ops_; }

std::map<mindspore::TypeId, EigGpuKernelMod::EigFunc> EigGpuKernelMod::func_map_ = {
  {kNumberTypeFloat32, &XdivyGpuKernelMod::LaunchKernel<float>},
  {kNumberTypeFloat64, &XdivyGpuKernelMod::LaunchKernel<double>}};
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Eig, EigGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
