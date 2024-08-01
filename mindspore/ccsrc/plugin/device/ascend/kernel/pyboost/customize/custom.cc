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
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore::kernel::pyboost {
namespace {

template <size_t N, std::size_t... Is>
auto GetTupleFrontImpl(const std::vector<BaseTensorPtr> &vecs, std::index_sequence<Is...>) {
  return std::make_tuple(vecs[Is]...);
}

template <size_t N>
auto GetTupleFront(const std::vector<BaseTensorPtr> &vecs) {
  return GetTupleFrontImpl<N>(vecs, std::make_index_sequence<N>());
}

template <typename T, typename... Vecs>
std::vector<T> ConcatVecs(const std::vector<T> &vec, const Vecs &... vecs) {
  std::vector<T> result = vec;
  (result.insert(result.end(), vecs.begin(), vecs.end()), ...);
  return result;
}

template <typename T, typename... Vecs>
std::vector<T> ConcatVecs(const Vecs &... vecs) {
  static_assert((std::is_same_v<T, typename Vecs::value_type> && ...), "All vectors must have the same type!");
  std::vector<T> result;
  (result.insert(result.end(), vecs.begin(), vecs.end()), ...);
  return result;
}

template <size_t N, typename... Ts>
auto GetKernelTuple(const std::vector<Ts> &... vecs) {
  const auto &new_vec = ConcatVecs(vecs...);
  if (new_vec.size() != N) {
    MS_LOG(EXCEPTION) << "config op input and output's size must be same, but get " << N << " with " << new_vec.size();
  }
  const auto &result = GetTupleFront<N>(new_vec);
  return result;
}

void LaunchCustomAclnn(const std::string &aclnn_name, const std::shared_ptr<OpRunner> &op,
                       std::vector<BaseTensorPtr> input_tensors, std::vector<BaseTensorPtr> output_tensors) {
  MS_EXCEPTION_IF_NULL(op);
  MS_LOG(DEBUG) << "Run device task custom " << aclnn_name << " start";
  MS_VLOG(VL_CUSTOM_OP) << "Run device task custom " << aclnn_name << " start";

  auto arg_num = input_tensors.size() + output_tensors.size();
  auto kernel_mod = GetCustomAclnnKernelMod(aclnn_name, arg_num);
  auto stream_id = op->stream_id();
  auto device_context = op->device_context();

  {
    // LAUNCH_ACLNN: LAUNCH_ACLNN(aclnnCumsum, device_context, op->stream_id(), input_tensor, dim_value, out_dtype,
    // op->output(0)); LAUNCH_ACLNN(aclnn_api, device_context, stream_id, ...)
    runtime::ProfilerRecorder aclnn_profiler(runtime::ProfilerModule::kPynative,
                                             runtime::ProfilerEvent::kPyBoostLaunchAclnn, aclnn_name, false);
    auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
    // TODO(jiaorui)
    auto res_tuple = GetKernelTuple<3>(input_tensors, output_tensors);
    auto [ws_size, executor_handle, release_function] =
      std::apply([&aclnn_name](const auto &... args) { return GEN_EXECUTOR(aclnn_name, args...); }, res_tuple);
    if (ws_size == 0) {
      DISPATCH_LAUNCH_KERNEL(device_context, aclnn_name, nullptr, 0, executor_handle, stream_ptr, release_function);
    } else {
      auto workspace_device_address =
        runtime::DeviceAddressUtils::CreateWorkspaceAddressWithoutKernelTensor(device_context, stream_id, ws_size);
      DISPATCH_LAUNCH_KERNEL(device_context, aclnn_name, workspace_device_address->GetMutablePtr(), ws_size,
                             executor_handle, stream_ptr, release_function);
    }
    static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
    if (sync) {
      if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
        MS_LOG(EXCEPTION) << "SyncStream failed for op " << aclnn_name;
      }
    } else {
      runtime::DeviceAddressUtils::ProcessCrossStreamAddress(aclnn_name, device_context, stream_id, input_tensors,
                                                             output_tensors);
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
