#include "plugin/device/gpu/kernel/random/multinomial_with_replacement_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/multinomial_with_replacement_impl.cuh" 

#include <random>

namespace mindspore {
namespace kernel {

bool MultinomialWithReplacementGpuKernelMod::CheckMultinomialWithReplacementShape() {
  size_t input_dims = input_shape_.size();
 
  if (input_dims != 1 && input_dims != 2) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it's input dims should be 1 or 2D, but got  " << input_dims << "D.";
    return false;
  }
  
  if (input_dims == 1) {
    distributions_ = 1;
    categories_ = input_shape_[0];
  } else {
    distributions_ = input_shape_[0];
    categories_ = input_shape_[1];
  }
  return true;
}

bool MultinomialWithReplacementGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (kernel_name_ == prim::kPrimMultinomialWithReplacement->name()) {
    auto kernel_ptr = std::make_shared<ops::MultinomialWithReplacement>(base_operator->GetPrim());
    num_samples_ = static_cast<size_t>(kernel_ptr->get_num_samples());
    seed_ = static_cast<int>(kernel_ptr->get_num_samples());
  } else {
    MS_LOG(ERROR) << "Get invalid kernel name : " << kernel_name_;
    return false;
  }
  
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  if (!states_init_) {
    CHECK_CURAND_RET_WITH_EXCEPT(curandCreateGenerator(&cu_rand_generator_, CURAND_RNG_PSEUDO_DEFAULT),
                                 "Failed to create generator");
    MS_EXCEPTION_IF_NULL(cu_rand_generator_);
    CHECK_CURAND_RET_WITH_EXCEPT(curandSetPseudoRandomGeneratorSeed(cu_rand_generator_, time(NULL)),
                                 "Failed to SetPseudoRandomGeneratorSeed");
    states_init_ = true;
  }
  
  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  rand_state_ = static_cast<curandState *>(allocator.AllocTensorMem(sizeof(curandState) * distributions_));
  
  return true;
}

int MultinomialWithReplacementGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
                                  const std::map<uint32_t, tensor::TensorPtr> &) {
  ResetResource();
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto kernel_ptr = std::make_shared<ops::MultinomialWithReplacement>(base_operator->GetPrim());
  num_samples_ = static_cast<size_t>(kernel_ptr->get_num_samples());
  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(input_shape_), LongToSize);
  
  auto output_shape = outputs.at(kIndex0)->GetShapeVector();
  (void)std::transform(output_shape.begin(), output_shape.end(), std::back_inserter(output_shape_), LongToSize);
  
  if (!CheckMultinomialWithReplacementShape()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it's input dims is invalid, must be 1D or 2D "
                  << " but got " << input_shape_.size() << "D";
    return KRET_RESIZE_FAILED;
  }
  return KRET_OK;
}

void MultinomialWithReplacementGpuKernelMod::ResetResource() noexcept {
  is_null_input_ = false;
  seed_ = -1;
  input_size_ = 0;
  output_size_ = 0;
  distributions_ = 0; 
  categories_ = 0;
  num_samples_ = 0;
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}


template <typename T>
bool MultinomialWithReplacementGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs) {
  int64_t *output_addr = GetDeviceAddress<int64_t>(outputs, kIndex0);
  T *probs_addr = GetDeviceAddress<T>(inputs, kIndex0);
  auto stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  std::random_device rd;
  int rng_seed = seed_ >= 0 ? seed_ : static_cast<int>(rd());    
  InitWRandState(rng_seed, distributions_, rand_state_, device_id_, stream);  
  int64_t probs_valid = 0;
  CheckProbs(distributions_, categories_, probs_addr, output_addr, device_id_, stream);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemcpyAsync(&probs_valid, output_addr, sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
    "For MultinomialWithReplacement, cudaMemcpy end failed");
  if (probs_valid == 1) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the rows of input must be non-negative, finite and have a non-zero sum.";
    return false;
  }
  MultinomialWithReplacement(distributions_, categories_, probs_addr, rand_state_, num_samples_, output_addr, device_id_, stream);
  return true;
}

const std::vector<std::pair<KernelAttr, MultinomialWithReplacementGpuKernelMod::KernelRunFunc>> &MultinomialWithReplacementGpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, MultinomialWithReplacementGpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
     &MultinomialWithReplacementGpuKernelMod::LaunchKernel<half>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
     &MultinomialWithReplacementGpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64),
     &MultinomialWithReplacementGpuKernelMod::LaunchKernel<double>},
  };
  return func_list;
}


MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, MultinomialWithReplacement, MultinomialWithReplacementGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore