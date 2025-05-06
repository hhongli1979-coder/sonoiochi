#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_INTERNAL_MOE_TOKEN_UNPERMUTE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_INTERNAL_MOE_TOKEN_UNPERMUTE_H_

#include "plugin/device/ascend/kernel/internal/internal_kernel.h"

namespace mindspore {
namespace kernel {
class InternalMoeTokenUnpermute : public internal::InternalBaseOp {
 public:
  InternalMoeTokenUnpermute() = default;
  ~InternalMoeTokenUnpermute() override = default;
  static internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs_ii,
                                              const internal::OutputsImmutableInfoList &outputs_ii,
                                              const std::vector<KernelTensor *> &ms_inputs,
                                              const std::vector<KernelTensor *> &ms_outputs);
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_INTERNAL_MOE_TOKEN_UNPERMUTE_H_ 