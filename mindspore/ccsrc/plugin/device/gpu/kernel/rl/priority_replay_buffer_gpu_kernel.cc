/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/rl/priority_replay_buffer_gpu_kernel.h"
#include <vector>
#include <random>
#include <algorithm>
#include <functional>

namespace mindspore {
namespace kernel {
using PriorityReplayBufferFactory = ReplayBufferFactory<PriorityReplayBuffer>;

PriorityReplayBufferCreateGpuKernel::~PriorityReplayBufferCreateGpuKernel() {
  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  allocator.FreeTensorMem(handle_device_);
}

bool PriorityReplayBufferCreateGpuKernel::Init(const CNodePtr &kernel_node) {
  const int64_t &capacity = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "capacity");
  const float &alpha = common::AnfAlgo::GetNodeAttr<float>(kernel_node, "alpha");
  const float &beta = common::AnfAlgo::GetNodeAttr<float>(kernel_node, "beta");
  const auto &schema = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "schema");
  const int64_t &seed0 = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed0");
  const int64_t &seed1 = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed1");

  unsigned int seed = 0;
  std::random_device rd;
  if (seed1 != 0) {
    seed = static_cast<unsigned int>(seed1);
  } else if (seed0 != 0) {
    seed = static_cast<unsigned int>(seed0);
  } else {
    seed = rd();
  }

  std::vector<size_t> schema_in_size;
  std::transform(schema.begin(), schema.end(), std::back_inserter(schema_in_size),
                 [](const int64_t &arg) -> size_t { return LongToSize(arg); });

  auto &factory = PriorityReplayBufferFactory::GetInstance();
  std::tie(handle_, prioriory_replay_buffer_) = factory.Create(seed, alpha, beta, capacity, schema_in_size);
  MS_EXCEPTION_IF_NULL(prioriory_replay_buffer_);

  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  handle_device_ = static_cast<int64_t *>(allocator.AllocTensorMem(sizeof(handle_)));
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpy(handle_device_, &handle_, sizeof(handle_), cudaMemcpyHostToDevice),
                                    "cudaMemcpy failed.");

  output_size_list_.push_back(sizeof(handle_));
  return true;
}

bool PriorityReplayBufferCreateGpuKernel::Launch(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                                 const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto handle = GetDeviceAddress<int64_t>(outputs, 0);
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemcpyAsync(handle, handle_device_, sizeof(handle_), cudaMemcpyDeviceToDevice, stream), "cudaMemcpy failed.");
  return true;
}

PriorityReplayBufferPushGpuKernel::~PriorityReplayBufferPushGpuKernel() {
  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  allocator.FreeTensorMem(handle_device_);
}

bool PriorityReplayBufferPushGpuKernel::Init(const CNodePtr &kernel_node) {
  handle_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "handle");
  prioriory_replay_buffer_ = PriorityReplayBufferFactory::GetInstance().GetByHandle(handle_);
  MS_EXCEPTION_IF_NULL(prioriory_replay_buffer_);

  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  handle_device_ = static_cast<int64_t *>(allocator.AllocTensorMem(sizeof(handle_)));
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpy(handle_device_, &handle_, sizeof(handle_), cudaMemcpyHostToDevice),
                                    "cudaMemcpy failed.");

  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t i = 0; i < input_num; i++) {
    TypeId type_id = AnfAlgo::GetInputDeviceDataType(kernel_node, i);
    size_t type_size = GetTypeByte(TypeIdToType(type_id));
    const std::vector<size_t> &shape = AnfAlgo::GetInputDeviceShape(kernel_node, i);
    size_t tensor_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
    input_size_list_.push_back(tensor_size);
  }

  output_size_list_.push_back(sizeof(handle_));
  return true;
}

bool PriorityReplayBufferPushGpuKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                               const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  // Return a placeholder in case of dead code eliminate optimization.
  auto handle = GetDeviceAddress<int64_t>(outputs, 0);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemcpyAsync(handle, handle_device_, sizeof(handle_), cudaMemcpyDeviceToDevice, stream), "cudaMemcpy failed.");

  return prioriory_replay_buffer_->Push(inputs, stream);
}

bool PriorityReplayBufferSampleGpuKernel::Init(const CNodePtr &kernel_node) {
  handle_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "handle");
  batch_size_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "batch_size");
  prioriory_replay_buffer_ = PriorityReplayBufferFactory::GetInstance().GetByHandle(handle_);
  MS_EXCEPTION_IF_NULL(prioriory_replay_buffer_);

  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  for (size_t i = 0; i < output_num; i++) {
    TypeId type_id = AnfAlgo::GetOutputDeviceDataType(kernel_node, i);
    size_t type_size = GetTypeByte(TypeIdToType(type_id));
    const std::vector<size_t> &shape = AnfAlgo::GetOutputDeviceShape(kernel_node, i);
    size_t tensor_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
    output_size_list_.push_back(tensor_size);
  }

  return true;
}

bool PriorityReplayBufferSampleGpuKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                                 const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto indices = GetDeviceAddress<size_t>(outputs, 0);
  auto weights = GetDeviceAddress<float>(outputs, 1);
  std::vector<AddressPtr> transition;
  for (size_t i = 2; i < outputs.size(); i++) {
    transition.push_back(outputs[i]);
  }

  return prioriory_replay_buffer_->Sample(batch_size_, indices, weights, transition,
                                          reinterpret_cast<cudaStream_t>(stream_ptr));
}

PriorityReplayBufferUpdateGpuKernel::~PriorityReplayBufferUpdateGpuKernel() {
  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  allocator.FreeTensorMem(handle_device_);
}

bool PriorityReplayBufferUpdateGpuKernel::Init(const CNodePtr &kernel_node) {
  auto indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  MS_EXCEPTION_IF_CHECK_FAIL(indices_shape.size() == 1, "The indices rank should be 1.");
  batch_size_ = indices_shape[0];

  handle_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "handle");
  prioriory_replay_buffer_ = PriorityReplayBufferFactory::GetInstance().GetByHandle(handle_);
  MS_EXCEPTION_IF_NULL(prioriory_replay_buffer_);

  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  handle_device_ = static_cast<int64_t *>(allocator.AllocTensorMem(sizeof(handle_)));
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpy(handle_device_, &handle_, sizeof(handle_), cudaMemcpyHostToDevice),
                                    "cudaMemcpy failed.");

  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t i = 0; i < input_num; i++) {
    TypeId type_id = AnfAlgo::GetInputDeviceDataType(kernel_node, i);
    size_t type_size = GetTypeByte(TypeIdToType(type_id));
    const std::vector<size_t> &shape = AnfAlgo::GetInputDeviceShape(kernel_node, i);
    size_t tensor_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
    input_size_list_.push_back(tensor_size);
  }

  output_size_list_.push_back(sizeof(handle_));
  return true;
}

bool PriorityReplayBufferUpdateGpuKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                                 const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto indices = GetDeviceAddress<size_t>(inputs, 0);
  auto priorities = GetDeviceAddress<float>(inputs, 1);
  auto handle = GetDeviceAddress<int64_t>(outputs, 0);

  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemcpyAsync(handle, handle_device_, sizeof(handle_), cudaMemcpyDeviceToDevice, stream), "cudaMemcpy failed.");

  return prioriory_replay_buffer_->UpdatePriorities(indices, priorities, batch_size_, stream);
}

bool PriorityReplayBufferDestroyGpuKernel::Init(const CNodePtr &kernel_node) {
  handle_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "handle");
  output_size_list_.push_back(sizeof(handle_));
  return true;
}

bool PriorityReplayBufferDestroyGpuKernel::Launch(const std::vector<AddressPtr> &inputs,
                                                  const std::vector<AddressPtr> &,
                                                  const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  PriorityReplayBufferFactory::GetInstance().Delete(handle_);

  // Apply host to device memory copy since it is not performance critical path.
  auto handle = GetDeviceAddress<float>(outputs, 0);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(handle, &handle_, sizeof(handle_), cudaMemcpyHostToDevice,
                                                    reinterpret_cast<cudaStream_t>(stream_ptr)),
                                    "cudaMemcpy failed.");
  return true;
}
}  // namespace kernel
}  // namespace mindspore
