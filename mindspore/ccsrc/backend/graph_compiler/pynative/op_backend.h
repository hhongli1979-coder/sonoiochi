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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_OP_BACKEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_OP_BACKEND_H_

#include <map>
#include <string>
#include <vector>
#include <memory>

#include "backend/graph_compiler/backend_base.h"
#include "runtime/pynative/op_compiler.h"
#include "runtime/pipeline/task/device_task.h"

namespace mindspore {
namespace compile {
class BACKEND_EXPORT OpBackend : public MindRTBackendBase {
 public:
  OpBackend(const std::string &backend_name, const std::string &device_name, uint32_t device_id)
      : MindRTBackendBase(backend_name, device_name, device_id) {}

  ~OpBackend() override = default;

  // Run single op in the PyNative mode.
  virtual void RunOp(const session::BackendOpRunInfoPtr &op_run_info, VectorRef *outputs);

  // Clear resource when python exit.
  void ClearOpExecutorResource() const;

  void RunViewKernelTask(const pynative::BaseOpRunInfo &base_op_run_info, const runtime::KernelTaskType &task_type,
                         bool enable_async);

  void RunAllocMemTask(DeviceContext *device_context, const tensor::BaseTensorPtr &tensor, bool enable_async);

  void set_forward_op_output_tensor_id(const std::map<std::string, size_t> &forward_op_output_tensor_id) {
    forward_op_output_tensor_id_ = forward_op_output_tensor_id;
  }

  // Execute all tasks in queue when lazy build is enabled in PyNative mode.
  void WaitTaskFinish() const override;

 protected:
  // CreateKernel, Transform and Schedule have not been finished when LazyBuild is enabled in PyNative mode.
  void CompileSingleOpGraph(const OpCompilerInfoPtr &op_compiler_info, const DeviceContext *device_context,
                            bool is_dynamic_shape = false) const;

  void ReleaseForwardOutput(const std::vector<ValuePtr> &input_values);

  void RunViewKernelTaskAsyncImpl(const runtime::KernelTaskType &task_type, DeviceContext *device_context,
                                  const device::DeviceAddressPtrList &input_addr_list,
                                  const device::DeviceAddressPtrList &output_addr_list, const size_t &stream_id);

  // SHOULD NOT BE HERE!!!
  // Cache forward op output value node tensor ref count of kernels for back propagation graph in PyNative mode.
  std::map<std::string, size_t> forward_op_output_tensor_id_;

 private:
  // Run op or dispatch  build task and run task.
  void RunOpImpl(bool single_op_cache_hit, const OpCompilerInfoPtr &op_compiler_info,
                 const session::BackendOpRunInfoPtr &op_run_info, VectorRef *outputs);
  // Dispatch task and execute the task in another thread.
  void DispatchOpTask(bool single_op_cache_hit, VectorRef *outputs, const OpCompilerInfoPtr &op_compiler_info,
                      const session::BackendOpRunInfoPtr &op_run_info);

  void UpdateOutput(const std::vector<session::KernelWithIndex> &output_nodes, VectorRef *const outputs) const;

  // In PyNative mode, the size of single op cache list will be increasing, which lead to memory cost increasing,
  // so the latest single op cache should be erased when cache list size exceeds threshold value.
  void EraseSingleOpCache(const GraphInfo &graph_info) const;

  void OpRunCallback(const std::shared_ptr<runtime::OpTaskContext> &context);
};

class BACKEND_EXPORT OpDynamicBackend : public OpBackend {
 public:
  OpDynamicBackend(const std::string &backend_name, const std::string &device_name, uint32_t device_id)
      : OpBackend(backend_name, device_name, device_id) {}

  ~OpDynamicBackend() override = default;

  void RunOp(const session::BackendOpRunInfoPtr &op_run_info, VectorRef *outputs) override;

 private:
  void RunOpImpl(bool single_op_cache_hit, const OpCompilerInfoPtr &op_compiler_info,
                 const session::BackendOpRunInfoPtr &op_run_info, VectorRef *outputs);

  void UpdateOutput(const session::BackendOpRunInfoPtr &op_run_info, const OpCompilerInfoPtr &op_compiler_info,
                    const vector<device::DeviceAddressPtr> &device_address_list, VectorRef *const outputs) const;

  void DispatchOpTask(VectorRef *outputs, const OpCompilerInfoPtr &op_compiler_info,
                      const session::BackendOpRunInfoPtr &op_run_info,
                      const vector<device::DeviceAddressPtr> &device_address_list);

  void OpRunCallback(const std::shared_ptr<runtime::OpTaskContext> &context);
};
using OpBackendPtr = std::shared_ptr<OpBackend>;
using OpDynamicBackendPtr = std::shared_ptr<OpDynamicBackend>;
}  // namespace compile
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_OP_BACKEND_H_
