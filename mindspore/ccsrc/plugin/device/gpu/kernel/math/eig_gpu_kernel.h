#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIG_GPU_KERNEL_H
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIG_GPU_KERNEL_H
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <complex>
#include <algorithm>
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/triangle_matrix_copy_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "include/common/utils/convert_utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/real_to_complex_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/transpose_impl.cuh"
#include "mindspore/core/ops/eig.h"

namespace mindspore {
namespace kernel {
template <typename T>
using Complex = mindspore::utils::Complex<T>;

template <typename T>
struct Complex_traits {};

template <typename T>
struct Complex_traits<Complex<T>> {
  using value_type = T;
};
class EigGpuKernelMod : public NativeGpuKernelMod {
  static constexpr size_t INPUT_NUM = 1;
  static constexpr size_t OUTPUT_NUM = 2;
 public:
  EigGpuKernelMod() { ResetResource(); }
  ~EigGpuKernelMod() = default;
  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) {
    //MS_LOG(EXCEPTION) << "chenyingxi is very handsome!";
              
    auto input_x = inputs.at(kIndex0);
    auto kernel_name = base_operator->name();
    dtype_ = input_x->GetDtype();
    auto kernel_ptr = std::make_shared<ops::Eig>(base_operator->GetPrim());
    MS_EXCEPTION_IF_NULL(kernel_ptr);
    compute_eigen_vectors_=kernel_ptr->get_compute_v();
    //compute_eigen_vectors_=false;
    if (compute_eigen_vectors_) {
      jobz_ = CUSOLVER_EIG_MODE_VECTOR;
    } else {
      jobz_ = CUSOLVER_EIG_MODE_NOVECTOR;
    }
    cusolver_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();

    auto iter = func_map_.find(dtype_);
    auto listiter=func_initSizelist_map_.find(dtype_);
    if (listiter == func_initSizelist_map_.end()||iter == func_map_.end()) {
       MS_LOG(EXCEPTION) << "Eig only support tensor with data type float32, "
                       "float64, but got typeid:"
                    << dtype_;
      return false;
    }
    //MS_LOG(EXCEPTION) << "chenyingxi is very handsome!";
    kernel_func_ = iter->second;
    InitSizeList_func_=listiter->second;
    return true;
  }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    if (kernel_func_ == nullptr) {
      MS_LOG(EXCEPTION) << "Please call init before call Launch and make sure init success ...";
    }
    //MS_LOG(EXCEPTION) << "Launch";
    return kernel_func_(this, inputs, workspace, outputs, stream_ptr);
  }

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) {
    auto kernel_name = base_operator->name();
    CHECK_KERNEL_INPUTS_NUM(inputs.size(), INPUT_NUM, kernel_name);
    CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), OUTPUT_NUM, kernel_name);
    ResetResource();
    /*int ret = NativeGpuKernelMod::Resize(base_operator, inputs, outputs);
    if (ret != 0) {
      return ret;
    }*/
    ShapeVector x_shape = inputs[kIndex0]->GetShapeVector();
    is_null_input_ = CHECK_SHAPE_NULL(x_shape, kernel_name, "input");
    if (is_null_input_) {
      InitSizeList_func_(this);
      return true;
    }
    if (x_shape.size() != kShape2dDims) {
      MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name << "', a should be 2D, but got [" << x_shape.size()
                        << "] dimensions.";
    }
    if (x_shape[kDim0] != x_shape[kDim1]) {
      MS_LOG(EXCEPTION) << "Wrong array shape. For '" << kernel_name
                        << "', a should be a squre matrix like [N X N], but got [" << x_shape[kDim0] << " X "
                        << x_shape[kDim1] << "].";
    }
    m_ = LongToSizeClipNeg(x_shape[kDim0]);
    InitSizeList_func_(this);
    return false;
  }
  
  /*std::vector<std::pair<KernelAttr, EigCpuKernelMod::EigFunc>> EigCpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &EigCpuKernelMod::LaunchKernel<float, float_complex>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &EigCpuKernelMod::LaunchKernel<double, double_complex>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &EigCpuKernelMod::LaunchKernel<float_complex, float_complex>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &EigCpuKernelMod::LaunchKernel<double_complex, double_complex>}};
*/
  std::vector<KernelAttr> GetOpSupport() {
    //MS_LOG(EXCEPTION) <<"GetOpSupport ";
    return std::vector<KernelAttr>{
      {KernelAttr()
         .AddInputAttr(kNumberTypeFloat32)
         .AddOutputAttr(kNumberTypeComplex64)
         .AddOutputAttr(kNumberTypeComplex64)}, 
        {KernelAttr()
         .AddInputAttr(kNumberTypeFloat64)
         .AddOutputAttr(kNumberTypeComplex128)
         .AddOutputAttr(kNumberTypeComplex128)},
         {KernelAttr()
         .AddInputAttr(kNumberTypeComplex64)
         .AddOutputAttr(kNumberTypeComplex64)
         .AddOutputAttr(kNumberTypeComplex64)},
    };
  }
 protected:
 template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    
     if constexpr (std::is_same_v<T, float>||std::is_same_v<T, double>) {
      using D = Complex<T>;
      using R=T;
        if (is_null_input_) {
          return true;
        }
        CHECK_CUSOLVER_RET_WITH_ERROR(cusolverDnSetStream(cusolver_handle_, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                      "CusolverDnSetStream failed");
        //可选参数
        uplo_ = CUBLAS_FILL_MODE_LOWER;
        size_t lda_ = m_;
        //--------------------初始化地址-----------------
        //input
        auto input_A_addr = GetDeviceAddress<R>(inputs, kDim0);
        //output
        auto output_value_addr = GetDeviceAddress<D>(outputs, kDim0); 
        D* output_vector_addr=nullptr;
        if(compute_eigen_vectors_)
          output_vector_addr = GetDeviceAddress<D>(outputs, kDim1);
        else
          output_vector_addr = GetDeviceAddress<D>(workspace, kDim6);
        //workspace
        int *devInfo = GetDeviceAddress<int>(workspace, kDim0);
        auto temp_A_copy_addr = GetDeviceAddress<R>(workspace, kDim1); 
        auto temp_A_complex_addr = GetDeviceAddress<D>(workspace, kDim2); 
        auto temp_value_addr = GetDeviceAddress<R>(workspace, kDim3); 
        auto temp_value_copy_addr = GetDeviceAddress<R>(workspace, kDim4); 
        auto transpose_vector_addr = GetDeviceAddress<D>(workspace, kDim5); 

        //------------开始工作----------
        
        //1.将输入的数据转化为complex
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(temp_A_copy_addr, input_A_addr, m_ * m_ * sizeof(R), cudaMemcpyDeviceToDevice,
                                                      reinterpret_cast<cudaStream_t>(stream_ptr)),
                                    "Copy to temp_A_copy_addr matrix failed");
        RealToComplex(m_*m_, reinterpret_cast<R *>(temp_A_copy_addr), reinterpret_cast<R *>(temp_A_complex_addr),
                      reinterpret_cast<cudaStream_t>(stream_ptr));
        //2.初始化output_vector_addr
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(output_vector_addr, temp_A_complex_addr, m_ * m_ * sizeof(D),
                                                  cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy input matrix failed");
        //3.input_shape与dev_input_axis
        size_t input_shape[kShape2dDims] = {m_, m_};
        size_t input_axis[kShape2dDims] = {1, 0};
        size_t *dev_input_shape = GetDeviceAddress<size_t>(workspace, kDim6);
        size_t *dev_input_axis = GetDeviceAddress<size_t>(workspace, 7UL);
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(dev_input_shape, input_shape, kShape2dDims * sizeof(size_t),
                                                  cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Malloc input shape workspace failed");
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(dev_input_axis, input_axis, kShape2dDims * sizeof(size_t),
                                                  cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Malloc input shape workspace failed");
        //4.转置一下output_vector_addr到transpose_vector_addr里
        CalTranspose(m_ * m_, output_vector_addr, dev_input_shape, dev_input_axis, kShape2dDims, transpose_vector_addr,
                    reinterpret_cast<cudaStream_t>(stream_ptr));
        //5.开始分解-----------------
        //5.1准备分解的缓冲区
        int lwork = 0;
        void *d_work = nullptr;
        if constexpr (std::is_same_v<T, float>) {
          cusolverDnCheevd_bufferSize(cusolver_handle_, jobz_, uplo_, m_, reinterpret_cast<cuComplex *>(output_vector_addr),
                                      lda_, temp_value_addr, &lwork);
        } else if constexpr (std::is_same_v<T, double>) {
          cusolverDnZheevd_bufferSize(cusolver_handle_, jobz_, uplo_, m_,
                                      reinterpret_cast<cuDoubleComplex *>(output_vector_addr), lda_, temp_value_addr, &lwork);
        }
        d_work = device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork);
        if (!d_work) {
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', GPU memory alloca failed.";
        }
        //5.2分解
        if constexpr (std::is_same_v<T, float>) {
          cusolverDnCheevd(cusolver_handle_, jobz_, uplo_, m_, reinterpret_cast<cuComplex *>(transpose_vector_addr), lda_, temp_value_addr,
                          reinterpret_cast<cuComplex *>(d_work), lwork, devInfo);
        } else if constexpr (std::is_same_v<T, double>) {
          cusolverDnZheevd(cusolver_handle_, jobz_, uplo_, m_, reinterpret_cast<cuDoubleComplex *>(transpose_vector_addr), lda_,
                          temp_value_addr, reinterpret_cast<cuDoubleComplex *>(d_work), lwork, devInfo);
        }
        //5.3把value转换成complex
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(temp_value_copy_addr, temp_value_addr, m_ * sizeof(R), cudaMemcpyDeviceToDevice,
                                                  reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy eigenvalue from workspace to host failed");
        RealToComplex(m_, reinterpret_cast<R *>(temp_value_copy_addr), reinterpret_cast<R *>(output_value_addr),
                      reinterpret_cast<cudaStream_t>(stream_ptr));
        
        //转置特征向量
        if(compute_eigen_vectors_)
          CalTranspose(m_ * m_, transpose_vector_addr, dev_input_shape, dev_input_axis, kShape2dDims, output_vector_addr,
                        reinterpret_cast<cudaStream_t>(stream_ptr));
        //
        device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(d_work);
        int info_gpu = 0;
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
                                  cudaMemcpyAsync(&info_gpu, devInfo, sizeof(int), cudaMemcpyDeviceToHost,
                                                  reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy eigenvalues to outpu failed");
        if (info_gpu != 0) {
          MS_LOG_EXCEPTION << kernel_name_ << " launch gpu kernel fail for dtype:" << dtype_;
        }
        return true;
      
      }
      else{
      using D = T;
      using R=typename Complex_traits<T>::value_type;
      if (is_null_input_) {
          return true;
        }
        CHECK_CUSOLVER_RET_WITH_ERROR(cusolverDnSetStream(cusolver_handle_, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                      "CusolverDnSetStream failed");
        //可选参数
        uplo_ = CUBLAS_FILL_MODE_LOWER;
        size_t lda_ = m_;
        //--------------------初始化地址-----------------
        //input
        auto input_A_addr = GetDeviceAddress<R>(inputs, kDim0);
        //output
        auto output_value_addr = GetDeviceAddress<D>(outputs, kDim0); 
        D* output_vector_addr=nullptr;
        if(compute_eigen_vectors_)
          output_vector_addr = GetDeviceAddress<D>(outputs, kDim1);
        else
          output_vector_addr = GetDeviceAddress<D>(workspace, kDim6);
        //workspace
        int *devInfo = GetDeviceAddress<int>(workspace, kDim0);
        //auto temp_A_copy_addr = GetDeviceAddress<R>(workspace, kDim1); 
        auto temp_A_complex_addr = GetDeviceAddress<D>(workspace, kDim1); 
        auto temp_value_addr = GetDeviceAddress<R>(workspace, kDim2); 
        auto temp_value_copy_addr = GetDeviceAddress<R>(workspace, kDim3); 
        auto transpose_vector_addr = GetDeviceAddress<D>(workspace, kDim4); 

        //------------开始工作----------
        
        //1.将输入的数据转化为complex
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(temp_A_complex_addr, input_A_addr, m_ * m_ * sizeof(D), cudaMemcpyDeviceToDevice,
                                                      reinterpret_cast<cudaStream_t>(stream_ptr)),
                                    "Copy to temp_A_copy_addr matrix failed");
        /*RealToComplex(m_*m_, reinterpret_cast<R *>(temp_A_copy_addr), reinterpret_cast<R *>(temp_A_complex_addr),
                      reinterpret_cast<cudaStream_t>(stream_ptr));*/ //不需要temp_A_copy_addr！！！！！！！！
        //2.初始化output_vector_addr
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(output_vector_addr, temp_A_complex_addr, m_ * m_ * sizeof(D),
                                                  cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy input matrix failed");
        //3.input_shape与dev_input_axis
        size_t input_shape[kShape2dDims] = {m_, m_};
        size_t input_axis[kShape2dDims] = {1, 0};
        size_t *dev_input_shape = GetDeviceAddress<size_t>(workspace, kDim5);
        size_t *dev_input_axis = GetDeviceAddress<size_t>(workspace, kDim6);
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(dev_input_shape, input_shape, kShape2dDims * sizeof(size_t),
                                                  cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Malloc input shape workspace failed");
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(dev_input_axis, input_axis, kShape2dDims * sizeof(size_t),
                                                  cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Malloc input shape workspace failed");
        //4.转置一下output_vector_addr到transpose_vector_addr里
        CalTranspose(m_ * m_, output_vector_addr, dev_input_shape, dev_input_axis, kShape2dDims, transpose_vector_addr,
                    reinterpret_cast<cudaStream_t>(stream_ptr));
        //5.开始分解-----------------
        //5.1准备分解的缓冲区
        int lwork = 0;
        void *d_work = nullptr;
        if constexpr (std::is_same_v<R, float>) {
          cusolverDnCheevd_bufferSize(cusolver_handle_, jobz_, uplo_, m_, reinterpret_cast<cuComplex *>(output_vector_addr),
                                      lda_, temp_value_addr, &lwork);
        } else if constexpr (std::is_same_v<R, double>) {
          cusolverDnZheevd_bufferSize(cusolver_handle_, jobz_, uplo_, m_,
                                      reinterpret_cast<cuDoubleComplex *>(output_vector_addr), lda_, temp_value_addr, &lwork);
        }
        d_work = device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork);
        if (!d_work) {
          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', GPU memory alloca failed.";
        }
        //5.2分解
        if constexpr (std::is_same_v<R, float>) {
          cusolverDnCheevd(cusolver_handle_, jobz_, uplo_, m_, reinterpret_cast<cuComplex *>(transpose_vector_addr), lda_, temp_value_addr,
                          reinterpret_cast<cuComplex *>(d_work), lwork, devInfo);
        } else if constexpr (std::is_same_v<R, double>) {
          cusolverDnZheevd(cusolver_handle_, jobz_, uplo_, m_, reinterpret_cast<cuDoubleComplex *>(transpose_vector_addr), lda_,
                          temp_value_addr, reinterpret_cast<cuDoubleComplex *>(d_work), lwork, devInfo);
        }
        //5.3把value转换成complex
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(temp_value_copy_addr, temp_value_addr, m_ * sizeof(R), cudaMemcpyDeviceToDevice,
                                                  reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy eigenvalue from workspace to host failed");
        RealToComplex(m_, reinterpret_cast<R *>(temp_value_copy_addr), reinterpret_cast<R *>(output_value_addr),
                      reinterpret_cast<cudaStream_t>(stream_ptr));
        
        //转置特征向量
        if(compute_eigen_vectors_)
          CalTranspose(m_ * m_, transpose_vector_addr, dev_input_shape, dev_input_axis, kShape2dDims, output_vector_addr,
                        reinterpret_cast<cudaStream_t>(stream_ptr));
        //
        device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(d_work);
        int info_gpu = 0;
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
                                  cudaMemcpyAsync(&info_gpu, devInfo, sizeof(int), cudaMemcpyDeviceToHost,
                                                  reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "Copy eigenvalues to outpu failed");
        if (info_gpu != 0) {
          MS_LOG_EXCEPTION << kernel_name_ << " launch gpu kernel fail for dtype:" << dtype_;
        }
        return true;
      }
     

  }

  // type
  //const static std::vector<KernelAttr> support_ops_;
  using EigFunc = std::function<bool(EigGpuKernelMod *, const std::vector<AddressPtr> &inputs,
                                     const std::vector<AddressPtr> &workspace, const std::vector<AddressPtr> &outputs,
                                     void *stream_ptr)>;
  

  EigFunc kernel_func_;

  using EigInitSizeListsFunc=std::function<void(EigGpuKernelMod *)>;
 
  EigInitSizeListsFunc InitSizeList_func_;
  // size
  size_t m_{1};
  template <typename T>
  void InitSizeLists()  {
    if constexpr (std::is_same_v<T, float>||std::is_same_v<T, double>) {
      using D = Complex<T>;
      using R=T;
      //MS_LOG(EXCEPTION) <<"InitSizeLists()中模板T的数据类型为: "<<typeid(T).name() ;
    // In/out matrix, eigenvector
    input_size_list_.push_back(m_ * m_ * sizeof(R));
    // Eigenvalues, cuda output original real scalar, should covert to complex<ft32/64>
    output_size_list_.push_back(m_ * sizeof(D));
    //output_size_list_.push_back(m_ * m_ *  sizeof(D));  // eigenvector output
    // Eigenvector if need
    if (compute_eigen_vectors_) {                                                                                                                                                                                                                                                      
      output_size_list_.push_back(m_ * m_ * sizeof(D));  // eigenvector output
    }

    workspace_size_list_.push_back(sizeof(int));
    // copy input
    workspace_size_list_.push_back(m_*m_ * sizeof(R));
    // turn input data into complex
    workspace_size_list_.push_back(m_*m_ * sizeof(D));
    //original cuda output eig value is real
    workspace_size_list_.push_back(m_ * sizeof(R));
    //before Transpose ,complex
    workspace_size_list_.push_back(m_ *sizeof(D));//value
    workspace_size_list_.push_back(m_*m_ *sizeof(D));//vector
    // Transpose scalar workspace
    workspace_size_list_.push_back(kShape2dDims * sizeof(size_t));
    workspace_size_list_.push_back(kShape2dDims * sizeof(size_t));
    if (!compute_eigen_vectors_) {
      workspace_size_list_.push_back(m_ * m_ * sizeof(D));
    }
    }else{
      using D = T;
      using R=typename Complex_traits<T>::value_type;
      //MS_LOG(EXCEPTION) <<"InitSizeLists()中模板T的数据类型为: "<<typeid(T).name() ;
    // In/out matrix, eigenvector
    input_size_list_.push_back(m_ * m_ * sizeof(R));
    // Eigenvalues, cuda output original real scalar, should covert to complex<ft32/64>
    output_size_list_.push_back(m_ * sizeof(D));
    //output_size_list_.push_back(m_ * m_ *  sizeof(D));  // eigenvector output
    // Eigenvector if need
    if (compute_eigen_vectors_) {                                                                                                                                                                                                                                                      
      output_size_list_.push_back(m_ * m_ * sizeof(D));  // eigenvector output
    }

    workspace_size_list_.push_back(sizeof(int));
    // copy input
    //workspace_size_list_.push_back(m_*m_ * sizeof(R));
    // turn input data into complex
    workspace_size_list_.push_back(m_*m_ * sizeof(D));
    //original cuda output eig value is real
    workspace_size_list_.push_back(m_ * sizeof(R));
    //before Transpose ,complex
    workspace_size_list_.push_back(m_ *sizeof(D));//value
    workspace_size_list_.push_back(m_*m_ *sizeof(D));//vector
    // Transpose scalar workspace
    workspace_size_list_.push_back(kShape2dDims * sizeof(size_t));
    workspace_size_list_.push_back(kShape2dDims * sizeof(size_t));


    }
    
    
  }

  TypeId dtype_{kNumberTypeFloat32};
  // cusolver params
  cusolverEigMode_t jobz_ = CUSOLVER_EIG_MODE_VECTOR;
  cusolverDnHandle_t cusolver_handle_{nullptr};
  cublasFillMode_t uplo_ = CUBLAS_FILL_MODE_LOWER;
  // check
  bool is_null_input_;
  bool compute_eigen_vectors_{false};
  void ResetResource() noexcept {
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
    m_ = 1;
    is_null_input_ = false;
  }
  
  static std::map<mindspore::TypeId, EigFunc> func_map_;
  static std::map<mindspore::TypeId,EigInitSizeListsFunc> func_initSizelist_map_;
};//EigGpuKernelMod
std::map<mindspore::TypeId, EigGpuKernelMod::EigFunc> EigGpuKernelMod::func_map_ = std::map<mindspore::TypeId, EigGpuKernelMod::EigFunc>{
    {kNumberTypeFloat32, &EigGpuKernelMod::LaunchKernel<float>},
    {kNumberTypeFloat64, &EigGpuKernelMod::LaunchKernel<double>},
    {kNumberTypeComplex64, &EigGpuKernelMod::LaunchKernel<Complex<float>>},
    {kNumberTypeComplex128, &EigGpuKernelMod::LaunchKernel<Complex<double>>}
    };
std::map<mindspore::TypeId,EigGpuKernelMod:: EigInitSizeListsFunc> EigGpuKernelMod::func_initSizelist_map_=std::map<mindspore::TypeId,EigInitSizeListsFunc>{
    {kNumberTypeFloat32, &EigGpuKernelMod::InitSizeLists<float>},
    {kNumberTypeFloat64, &EigGpuKernelMod::InitSizeLists<double>},
    {kNumberTypeComplex64, &EigGpuKernelMod::InitSizeLists<Complex<float>>},
    {kNumberTypeComplex128, &EigGpuKernelMod::InitSizeLists<Complex<double>>}
    };
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Eig, EigGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIG_GPU_KERNEL_H_
