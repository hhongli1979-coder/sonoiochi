#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_TO_SPARSE_SET_OPERATION_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_TO_SPARSE_SET_OPERATION_CPU_KERNEL_H_

#include <vector>
#include <map>
#include <unordered_map>
#include <set>
#include <utility>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
// using std::unordered_map;
using std::set;
using std::map;

#define unordered_map map

class SparseToSparseSetOperationCpuKernelMod : public NativeCpuKernelMod, public MatchKernelHelper<SparseToSparseSetOperationCpuKernelMod> {
 public:
  SparseToSparseSetOperationCpuKernelMod() = default;
  ~SparseToSparseSetOperationCpuKernelMod() override = default;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }
  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs,
             const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) override;
  std::vector<KernelTensorPtr> GetOutputs() override { return outputs_; }

  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;
  
  template<class T>
  static void bing(unordered_map<uint64_t, set<T>> &set1, unordered_map<uint64_t, set<T>> &set2);
  template<class T>
  static void jiao(unordered_map<uint64_t, set<T>> &set1, unordered_map<uint64_t, set<T>> &set2);
 template<class T>    
 static void cha(unordered_map<uint64_t, set<T>> &set1, unordered_map<uint64_t, set<T>> &set2);

 protected:
  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
  template <typename S, typename T>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                    const std::vector<kernel::AddressPtr> &outputs);
					
  bool validation_;
  std::string operation_;
  std::string kernel_name_;
  int64_t dim_a_;
  int64_t dim_b_;
  int64_t indices_cnt_a_;
  int64_t indices_cnt_b_;
  std::vector<TypeId> types_;
  std::vector<KernelTensorPtr> outputs_ = {};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_TO_SPARSE_SET_OPERATION_CPU_KERNEL_H_
                                                                                                                 
