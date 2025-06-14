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

#ifndef MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_GRAPH_EXTENSION_H_
#define MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_GRAPH_EXTENSION_H_
#include <vector>
#include <tuple>
#include <string>
#include <memory>
#include "ms_extension/common/tensor.h"
#include "ms_extension/common/utils.h"
#include "mindspore/ccsrc/debug/profiler/profiler.h"
#include "mindspore/ccsrc/include/common/utils/tensor_utils.h"
#include "mindspore/ccsrc/pynative/pynative_utils.h"
#include "common/kernel_tensor.h"

namespace ms {
namespace graph {
using KernelTensor = mindspore::kernel::KernelTensor;

/**
 * @class GraphRunner
 * @brief [API] Represents a runner for PyBoost operations, providing methods to manage execution, memory allocation,
 * and kernel launches.
 */
class EXTENSION_EXPORT GraphRunner : public std::enable_shared_from_this<GraphRunner> {
 public:
  /**
   * @brief Constructs a GraphRunner with the specified operation name.
   * @param op_name The name of the operation.
   */
  explicit GraphRunner(const std::string &op_name) : _op_name_(op_name) {}

  /**
   * @brief Virtual destructor for GraphRunner.
   */
  virtual ~GraphRunner() = default;

  /**
   * @brief [API] Executes the PyBoost operation with the given inputs and outputs.
   * @param inputs The input tensors.
   * @param outputs The output tensors.
   */
  void Run(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs);

  /**
   * @brief [API] Calculates the workspace size required for the operation.
   * @return The size of the workspace in bytes. Default is 0.
   */
  virtual size_t CalcWorkspace() { return 0; }

  /**
   * @brief [API] Launches the kernel for the operation.
   */
  virtual void LaunchKernel() = 0;

  /**
   * @brief [API] Retrieves the operation name associated with this runner.
   * @return The operation name as a string.
   */
  const std::string &op_name() const { return _op_name_; }

  /**
   * @brief [API] Retrieves the input tensors.
   * @return A reference to the vector of input tensors.
   */
  const std::vector<ms::Tensor> &inputs() const { return _inputs_; }

  /**
   * @brief [API] Retrieves the output tensors.
   * @return A reference to the vector of output tensors.
   */
  const std::vector<ms::Tensor> &outputs() const { return _outputs_; }

  /**
   * @brief [API] Retrieves the stream ID associated with this runner.
   * @return The stream ID as an unsigned integer.
   */
  uint32_t stream_id() const { return _stream_id_; }

  /**
   * @brief [API] Retrieves the stream associated with this runner.
   * @return A pointer to the stream.
   */
  void *stream() { return _stream_; }

  /**
   * @brief [API] Retrieves the workspace pointer for the operation.
   * @return A pointer to the workspace memory.
   */
  void *workspace_ptr() { return _workspace_ptr_; }

  // The name of the operation.
  std::string _op_name_;
  // The input tensors.
  std::vector<ms::Tensor> _inputs_;
  // The output tensors.
  std::vector<ms::Tensor> _outputs_;

  void SetKernelTensorInputs(const std::vector<KernelTensor *> &inputs);
  void SetKernelTensorOutputs(const std::vector<KernelTensor *> &outputs);
  void SetKernelTensorWorkspace(const std::vector<KernelTensor *> &ws);
  // The stream ID for the operation.
  size_t _stream_id_{0};
  // The stream associated with the operation.
  void *_stream_{nullptr};
  // The device context for the operation.
  mindspore::device::DeviceContext *_device_context_{nullptr};
  // Pointer to the workspace memory.
  void *_workspace_ptr_{nullptr};
};

using GraphRunnerPtr = std::shared_ptr<GraphRunner>;
}  // namespace graph
}  // namespace ms
#endif  // MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_GRAPH_EXTENSION_H_
