/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/pyboost/customize/custom.h"
#include <string>
#include "plugin/device/ascend/kernel/pyboost/auto_generate/custom.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/kernel/opapi/aclnn/custom_aclnn_kernel_factory.h"
#include "runtime/device/device_address_utils.h"

namespace mindspore::kernel::pyboost {
namespace {

std::vector<KernelTensor *> GetKernelTensor(std::vector<BaseTensorPtr> tensors) {
  std::vector<KernelTensor *> kernel_tensors;
  for (const auto &tensor : tensors) {
    runtime::DeviceAddressUtils::CreateKernelTensor(tensor);
    auto device_address = std::static_pointer_cast<device::DeviceAddress>(tensor->device_address());
    MS_EXCEPTION_IF_NULL(device_address);
    kernel_tensors.emplace_back(device_address->kernel_tensor().get());
  }
  return kernel_tensors;
}

void LaunchCustomAclnn(const std::string &aclnn_name, const std::shared_ptr<OpRunner> &op,
                       std::vector<BaseTensorPtr> input_tensors, std::vector<BaseTensorPtr> output_tensors) {
  MS_EXCEPTION_IF_NULL(op);
  MS_LOG(DEBUG) << "Run device task custom " << aclnn_name << " start";
  MS_VLOG(VL_CUSTOM_OP) << "Run device task custom " << aclnn_name << " start";

  auto input_kernel_tensors = GetKernelTensor(input_tensors);
  auto output_kernel_tensors = GetKernelTensor(output_tensors);
  auto arg_num = input_tensors.size() + output_tensors.size();
  // TODO(jiaorui)  create custom kernel cache?
  auto kernel_mod = GetCustomAclnnKernelMod(aclnn_name, arg_num);
  auto stream_id = op->stream_id();
  auto device_context = op->device_context();
  // KernelMod resize
  if (kernel_mod->Resize(input_kernel_tensors, output_kernel_tensors) == kernel::KRET_RESIZE_FAILED) {
    MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Kernel build failed:#dmsg#Ascend kernel op [" << aclnn_name
                               << "] resize failed.";
  }
  // Get workspace address
  const auto &workspace_device_address =
    PyBoostUtils::CreateWorkSpaceDeviceAddress(kernel_mod, device_context, aclnn_name);
  const auto &workspace_kernel_tensors = PyBoostUtils::GetKernelTensorFromAddress(workspace_device_address);

  // LAUNCH_ACLNN(aclnnCustom, device_context, op->stream_id(), input_tensor, output_tensor[0]);
  {
    runtime::ProfilerRecorder aclnn_profiler(runtime::ProfilerModule::kPynative,
                                             runtime::ProfilerEvent::kPyBoostLaunchAclnn, aclnn_name, false);
    auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
    if (!kernel_mod->Launch(input_kernel_tensors, workspace_kernel_tensors, output_kernel_tensors, stream_ptr)) {
      MS_LOG(EXCEPTION) << "Launch kernel failed, name: " << aclnn_name;
    }
    // TODO(jiaorui) LaunchKernel different   no sync
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync) {
      if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
        MS_LOG(EXCEPTION) << "SyncStream failed for op " << aclnn_name;
      }
    } else {
      runtime::DeviceAddressUtils::ProcessCrossStreamAddress(aclnn_name, device_context, stream_id, input_tensors,
                                                             output_tensors[0]);
    }
  }
  MS_LOG(DEBUG) << "Run device task custom " << aclnn_name << " end";
  MS_VLOG(VL_CUSTOM_OP) << "Run device task custom " << aclnn_name << " end";
}
}  // namespace

tensor::BaseTensorPtr CustomAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                            const ValueTuplePtr &tensors_tensor_list) {
  MS_EXCEPTION_IF_NULL(op);
  MS_EXCEPTION_IF_NULL(tensors_tensor_list);
  MS_LOG(DEBUG) << "Start custom ascend customize";
  MS_VLOG(VL_CUSTOM_OP) << "Start custom ascend customize";
  OpRunner::InferOpOutput(op, tensors_tensor_list);
  // ValueTuple to std::vector
  // ValueTuple to std::vector
  std::vector<BaseTensorPtr> tensors_tensor_list_vector = ConvertValueTupleToVector<BaseTensorPtr>(tensors_tensor_list);
  auto device_context = op->device_context();
  PyBoostUtils::PrepareOpInputs(device_context, op->stream_id(), tensors_tensor_list_vector);
  for (size_t i = 0; i < tensors_tensor_list_vector.size(); i++) {
    MS_VLOG(VL_CUSTOM_OP) << "debug tensor: " << tensors_tensor_list_vector[i]->ToStringRepr();
  }
  PyBoostUtils::PrepareOpOutputs(device_context, op->stream_id(), op->outputs());
  for (size_t i = 0; i < op->outputs().size(); i++) {
    MS_VLOG(VL_CUSTOM_OP) << "output debug tensor: " << op->outputs()[i]->ToStringRepr();
  }

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, tensors_tensor_list_vector]() {
    auto primitive = op->primitive();
    auto aclnn_name = GetValue<std::string>(primitive->GetAttr("reg_op_name"));

    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, tensors_tensor_list_vector);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
    LaunchCustomAclnn(aclnn_name, op, tensors_tensor_list_vector, op->outputs());
  }));
  return op->output(0);
}
}  // namespace mindspore::kernel::pyboost
