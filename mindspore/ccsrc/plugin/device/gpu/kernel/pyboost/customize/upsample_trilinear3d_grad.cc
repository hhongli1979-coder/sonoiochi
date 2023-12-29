/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/pyboost/customize/upsample_trilinear3d_grad.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "kernel/pyboost/py_boost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void UpsampleTrilinear3DGradGPUCall(const std::shared_ptr<OpRunner> &op, const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs, void *stream) {
  auto op_name = op->primitive()->name();
  auto gpu_kernel = PyBoostUtils::CreateKernelMod(op->primitive(), op_name, op->device_context(), inputs, outputs);
  MS_EXCEPTION_IF_NULL(gpu_kernel);
  if (gpu_kernel->Resize(inputs, outputs) == kernel::KRET_RESIZE_FAILED) {
    MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Kernel build failed:#dmsg#Build gpu operator[" << op_name << "] resize failed";
  }

  // Get workspace kernel tensors
  const auto &workspace_device_address =
    PyBoostUtils::CreateWorkSpaceDeviceAddress(gpu_kernel, op->device_context(), op_name);
  auto workspace_kernel_tensors = PyBoostUtils::GetKernelTensorFromAddress(workspace_device_address);
  if (!gpu_kernel->Launch(inputs, workspace_kernel_tensors, outputs, stream)) {
    MS_LOG(EXCEPTION) << "Launch kernel " << op_name << " failed";
  }
  MS_LOG(DEBUG) << op_name << " Launch end";
}

tensor::TensorPtr UpsampleTrilinear3DGradGPUCustomize(const std::shared_ptr<OpRunner> &op,
                                                      const TensorPtr &input_tensor, const ValueTuplePtr &input_size,
                                                      const std::optional<ValueTuplePtr> &output_size,
                                                      const std::optional<ValueTuplePtr> &scale_factors,
                                                      const BoolImmPtr &align_corners) {
  auto op_name = op->primitive()->name();
  MS_LOG(DEBUG) << op_name << " Call Start";
  // No need to get default_stream here, after the multi-stream feature is complete.
  auto stream = device::gpu::GPUDeviceManager::GetInstance().default_stream();

  OpRunner::InferOpOutput(op, input_tensor, input_size, output_size, scale_factors, align_corners);
  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(op->device_context(), input_tensor);
  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->outputs());

  PyBoostUtils::DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>(
    [op, stream, input_tensor, input_size, output_size, scale_factors, align_corners]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();

      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      // Get inputs kernel tensors, the not-tensor value will malloc here
      const auto &input_address_info = PyBoostUtils::GetAddressInfo(
        device_context, op->input_abs(), input_tensor, input_size, output_size, scale_factors, align_corners);
      // Get outputs kernel tensors
      const auto &output_address_info = PyBoostUtils::GetAddressInfo(device_context, {op->output_abs()}, outputs);
      UpsampleTrilinear3DGradGPUCall(op, input_address_info.first, output_address_info.first, stream);
    }));
  MS_LOG(DEBUG) << op_name << " Call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
