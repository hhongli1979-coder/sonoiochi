/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0
 */
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/nsa_compress_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <string>
#include "kernel/ascend/acl_ir/op_api_convert.h"

namespace mindspore {
namespace kernel {
namespace nsa_compress {

void NsaCompressAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &outputs) {
  block_ = device::ascend::ConvertKernelTensor<int64_t>(inputs[kIndex2]);
  stride_ = device::ascend::ConvertKernelTensor<int64_t>(inputs[kIndex3]);
  seq_len_ = device::ascend::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex4]);

  layout_ = "TND";
  seq_len_type_ = 0;
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], seq_len_, layout_, block_, stride_, seq_len_type_,
                        outputs[kIndex0]);
}

bool NsaCompressAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                               const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  MS_LOG(DEBUG) << "Run aclnnNsaCompress in kernel_mod_impl";
  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], seq_len_, layout_, block_, stride_, seq_len_type_,
        outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(NsaCompress, NsaCompressAscend);

}  // namespace nsa_compress
}  // namespace kernel
}  // namespace mindspore
