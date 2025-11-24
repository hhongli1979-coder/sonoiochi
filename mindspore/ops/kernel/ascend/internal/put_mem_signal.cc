/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/internal/put_mem_signal.h"

#include <memory>
#include "include/runtime/hardware_abstract/kernel_base/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr InternalPutMemSignal::CreateKernel(const internal::InputsImmutableInfoList &inputs_ii,
                                                   const internal::OutputsImmutableInfoList &outputs_ii,
                                                   const std::vector<KernelTensor *> &ms_inputs,
                                                   const std::vector<KernelTensor *> &ms_outputs) {
  // auto target_address = ms_inputs[0]->device_address();
  // auto signal_address = ms_inputs[5]->device_address();
  // MS_EXCEPTION_IF_NULL(target_address);
  // MS_EXCEPTION_IF_NULL(signal_address);
  // if (!target_address->is_symmetric_memory() || !signal_address->is_symmetric_memory()) {
  //   MS_LOG(EXCEPTION) << "PutMemSignal target and signal only support share memory, but target address is share memory: " << target_address->is_symmetric_memory()
  //                     << ", signal_address is share memory: " << signal_address->is_symmetric_memory();
  // }

  // auto target_out_address = ms_outputs[0]->device_address();
  // auto signal_out_address = ms_outputs[1]->device_address();
  // MS_EXCEPTION_IF_NULL(target_out_address);
  // MS_EXCEPTION_IF_NULL(signal_out_address);
  // if(target_out_address != target_address || signal_out_address != signal_address) {
  //   MS_LOG(EXCEPTION) << "PutMemSignal target and signal out address must be same as input, but target in address: " << target_address
  //                     << ", signal in address: " << signal_address
  //                     << ", target out address: " << target_out_address
  //                     << ", signal out address: " << signal_out_address;
  // }
  // uint32_t index = 0;
  // for (auto ms_input : ms_inputs) {
  //   MS_EXCEPTION_IF_NULL(ms_input);
  //   auto input_address = ms_input->device_address();
  //   MS_EXCEPTION_IF_NULL(input_address);
  //   if(input_address->GetDeviceType() == device::DeviceType::kAscend) {
  //     MS_LOG(EXCEPTION) << "PutMemSignal input " << index << " only support ascend device, but input device type: " << input_address->GetDeviceType();
  //   }
  //   index++;
  // }
  param_.signal_op = ms_inputs[8]->GetValueWithCheck<int64_t>();
  param_.target_pe = ms_inputs[9]->GetValueWithCheck<int64_t>();
  param_.non_blocking = ms_inputs[10]->GetValueWithCheck<bool>();
  return internal::CreatePutMemSignalOp(inputs_ii, outputs_ii, param_, internal::kInternalPutMemSignalOpName);
}

MS_INTERNAL_KERNEL_FACTORY_REG(PutMemSignal, internal::kInternalPutMemSignalOpName, InternalPutMemSignal);
REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(PutMemSignal, INPUT_NUM_8, INDEX_0, INDEX_1, INDEX_2, INDEX_3, INDEX_4, INDEX_5, INDEX_6, INDEX_7);
}  // namespace kernel
}  // namespace mindspore