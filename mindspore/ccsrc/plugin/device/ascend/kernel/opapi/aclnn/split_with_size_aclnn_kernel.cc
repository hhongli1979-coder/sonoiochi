//
// Created by s30033242 on 2024/3/5.
//

#include "plugin/device/ascend/kernel/opapi/aclnn/split_with_size_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <map>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

int64_t SplitWithSizeAscend::GetDimValue(KernelTensor *axis_ptr) const noexcept {
  auto axis_vec = transform::ConvertKernelTensor<std::vector<int64_t>>(axis_ptr);
  auto dim = axis_vec[0];
  return dim;
}

//int64_t SplitwithsizeAscend::GetSectionValue(KernelTensor *axis_ptr) const noexcept {
//  auto axis_vec = transform::ConvertKernelTensor<std::vector<int64_t>>(axis_ptr);
//  return axis_vec;
//}

void SplitWithSizeAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "kernelMod" ;
  auto axis = GetDimValue(inputs[kIndex2]);
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], axis, outputs);
}

bool SplitWithSizeAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                               const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto axis = GetDimValue(inputs[kIndex2]);
  ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, inputs[kIndex0], inputs[kIndex1], axis, outputs));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(SplitWithSize, SplitWithSizeAscend);
}   // namespace kernel
}   // namespace mindspore