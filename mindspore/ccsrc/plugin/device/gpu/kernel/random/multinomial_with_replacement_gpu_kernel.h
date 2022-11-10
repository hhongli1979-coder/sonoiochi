#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_MULTINOMIAL_WITH_REPLACEMENT_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_MULTINOMIAL_WITH_REPLACEMENT_GPU_KERNEL_H_

#include <curand_kernel.h>
#include "mindspore/core/ops/multinomial_with_replacement.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"


namespace mindspore {
namespace kernel {
class MultinomialWithReplacementGpuKernelMod : public NativeGpuKernelMod, public MatchKernelHelper<MultinomialWithReplacementGpuKernelMod> {
 public:
  MultinomialWithReplacementGpuKernelMod() { ResetResource(); }
  ~MultinomialWithReplacementGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *cuda_stream) override {
    if (is_null_input_) {
      return true;
    }
    cuda_stream_ = cuda_stream;
    
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;
  
  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;
  
  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;
  
  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
  void ResetResource() noexcept;
  
  bool CheckMultinomialWithReplacementShape();

  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);

  bool is_null_input_{false};
  bool states_init_{false};
  int seed_;
  void *cuda_stream_{nullptr};
  std::vector<size_t> input_shape_;
  std::vector<size_t> output_shape_;
  size_t input_size_;
  size_t output_size_;
  size_t distributions_; 
  size_t categories_;
  size_t num_samples_;
  curandGenerator_t cu_rand_generator_{nullptr};
  curandState *rand_state_;
};
}  // namespace kernel
}  // namespace mindspore

#endif