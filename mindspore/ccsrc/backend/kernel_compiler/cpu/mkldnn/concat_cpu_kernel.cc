/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "backend/kernel_compiler/cpu/mkldnn/concat_cpu_kernel.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
void ConcatMKLCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  input_num_ = AnfAlgo::GetInputTensorNum(kernel_node);
  CheckParam(kernel_node);
  int axis = LongToInt(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, AXIS));
  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  std::vector<dnnl::memory::desc> src_mem_desc_list;
  for (size_t i = 0; i < input_num_; i++) {
    std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    dnnl::memory::desc src_mem_desc = GetDefaultMemDesc(src_shape);
    src_mem_desc_list.push_back(src_mem_desc);
    AddArgument(DNNL_ARG_MULTIPLE_SRC + i, src_mem_desc);
  }

  dnnl::memory::desc dst_mem_desc = GetDefaultMemDesc(dst_shape);
  auto concat_pd = dnnl::concat::primitive_desc(dst_mem_desc, axis, src_mem_desc_list, MKLKernelEngine::Get().engine());
  auto concat_desc = dnnl::concat(concat_pd);
  primitive_ = std::make_shared<dnnl::concat>(concat_desc);
  AddArgument(DNNL_ARG_DST, dst_mem_desc);
}

bool ConcatMKLCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                           const std::vector<kernel::AddressPtr> & /*workspace*/,
                           const std::vector<kernel::AddressPtr> &outputs) {
  for (size_t i = 0; i < input_num_; i++) {
    SetArgumentHandle(DNNL_ARG_MULTIPLE_SRC + i, inputs[i]->addr);
  }
  SetArgumentHandle(DNNL_ARG_DST, outputs[0]->addr);
  ExecutePrimitive();
  return true;
}

void ConcatMKLCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but ConcatMKLCPUKernel needs 1 output.";
  }
}
}  // namespace kernel
}  // namespace mindspore
