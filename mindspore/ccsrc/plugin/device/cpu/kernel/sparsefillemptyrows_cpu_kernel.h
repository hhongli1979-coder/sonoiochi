#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSEFILLEMPTYROWS_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSEFILLEMPTYROWS_CPU_KERNEL_H_
#include <vector>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"


namespace mindspore { 
namespace kernel {
class SparseFillEmptyRowsCpuKernelMod : public DeprecatedNativeCpuKernelMod {
public: 
  SparseFillEmptyRowsCpuKernelMod () = default; 
  ~SparseFillEmptyRowsCpuKernelMod () override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override ;//{
    // return kernel_func_(this, inputs, workspace, outputs);
  // }

protected: 
  std::vector<KernelAttr> GetOpSupport() override;

private:
  template <typename T>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs);
  // using SparseFillEmptyRowsFunc =
  //   std::function<bool(SparseFillEmptyRowsCpuKernelMod *, const std::vector<kernel::AddressPtr> &,
  //                      const std::vector<kernel::AddressPtr> &)>;
  // static std::vector<std::pair<KernelAttr, SparseFillEmptyRowsFunc>> func_list_;
  // SparseFillEmptyRowsFunc kernel_func_;

  CNodePtr node_ptr;
  TypeId output_indices_type_;
  TypeId output_values_type_;
  TypeId output_empty_row_indicator_type_;
  TypeId output_reverse_index_type_;

};

} // namespace kernel 
} // namespace mindspore

#endif