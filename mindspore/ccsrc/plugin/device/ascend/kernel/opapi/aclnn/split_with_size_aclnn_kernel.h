//
// Created by s30033242 on 2024/3/5.
//

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_SPLIT_TENSOR_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_SPLIT_TENSOR_ACLNN_KERNEL_MOD_H_

#include <vector>
#include <utility>
#include "ops/base_operator.h"
#include "plugin/device/ascend/kernel/opapi/aclnn_kernel_mod.h"
#include "transform/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {

class SplitWithSizeAscend : public AclnnKernelMod {
 public:
  SplitWithSizeAscend() : AclnnKernelMod(std::move("aclnnSplitWithSize")) {}
  ~SplitWithSizeAscend() = default;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()

  int64_t GetDimValue(KernelTensor *axis_ptr) const noexcept;

 protected:
  std::vector<int64_t> dims_{};
};
}   // namespace kernel
}   // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_SPLIT_TENSOR_ACLNN_KERNEL_MOD_H_
