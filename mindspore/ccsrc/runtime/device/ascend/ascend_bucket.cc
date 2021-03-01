/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/ascend_bucket.h"

#include <vector>
#include <memory>
#include <map>
#include <string>
#include "runtime/mem.h"
#include "external/hccl/hccl.h"
#include "runtime/device/ascend/ascend_memory_pool.h"
#include "backend/kernel_compiler/hccl/hcom_util.h"
#include "backend/kernel_compiler/hccl/hccl_context.h"
#include "runtime/device/memory_manager.h"
#include "runtime/device/kernel_runtime_manager.h"
#include "runtime/device/ascend/ascend_event.h"
#include "runtime/device/ascend/kernel_build_ascend.h"
#include "runtime/device/ascend/kernel_select_ascend.h"
#include "utils/profile.h"
#include <mindspore/ccsrc/frontend/parallel/context.h>

#define CHECK_ASCEND_RT_WITH_EXCEPTION(expression, message)    \
  {                                                            \
    rtError_t ret = (expression);                              \
    if (ret != RT_ERROR_NONE) {                                \
      MS_LOG(EXCEPTION) << message << ", error code: " << ret; \
    }                                                          \
  }

namespace mindspore::device::ascend {
namespace {
const std::map<TypeId, size_t> type_map = {{kNumberTypeBool, 1},    {kNumberTypeInt, 4},     {kNumberTypeInt8, 1},
                                           {kNumberTypeInt16, 2},   {kNumberTypeInt32, 4},   {kNumberTypeInt64, 8},
                                           {kNumberTypeUInt, 4},    {kNumberTypeUInt8, 1},   {kNumberTypeUInt16, 2},
                                           {kNumberTypeUInt32, 4},  {kNumberTypeUInt64, 8},  {kNumberTypeFloat, 4},
                                           {kNumberTypeFloat16, 2}, {kNumberTypeFloat32, 4}, {kNumberTypeFloat64, 8}};

ValueNodePtr ConstructRunOpValueNode(const std::shared_ptr<session::KernelGraph> &graph,
                                     const tensor::TensorPtr &input_tensor) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto value_node = std::make_shared<ValueNode>(input_tensor);
  MS_EXCEPTION_IF_NULL(value_node);
  // construct abstract of value node
  auto type_of_tensor = input_tensor->Dtype();
  auto shape_of_tensor = input_tensor->shape();
  auto abstract = std::make_shared<abstract::AbstractTensor>(type_of_tensor, shape_of_tensor);
  value_node->set_abstract(abstract);
  // add value node to graph
  auto input_value_node = graph->NewValueNode(value_node);
  graph->AddValueNodeToGraph(input_value_node);
  return input_value_node;
}

// create a mul single run op graph
std::shared_ptr<session::KernelGraph> ConstructGraphBasedOnSingleOp(
  const std::string &op_name, const std::vector<TypeId> &input_dtypes, const std::vector<ShapeVector> &input_shapes,
  const std::vector<TypeId> &output_dtypes, const std::vector<std::vector<size_t>> &output_shapes) {
  auto graph = std::make_shared<session::KernelGraph>();
  std::vector<AnfNodePtr> inputs;
  // set input[0]
  PrimitivePtr op_prim = std::make_shared<Primitive>(op_name);
  MS_EXCEPTION_IF_NULL(op_prim);
  inputs.push_back(std::make_shared<ValueNode>(op_prim));
  // construct real input
  if (input_dtypes.size() != input_shapes.size()) {
    MS_LOG(EXCEPTION) << " input_dtypes size should equal to input_shapes size";
  }
  auto input_num = input_dtypes.size();
  for (size_t i = 0; i < input_num; ++i) {
    auto tensor = std::make_shared<tensor::Tensor>(input_dtypes[i], input_shapes[i]);
    auto value_node = ConstructRunOpValueNode(graph, tensor);
    inputs.push_back(value_node);
  }
  // obtain cnode
  auto cnode = graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(cnode);
  // get output dynamic shape info
  AnfAlgo::SetNodeAttr(kAttrOutputIsDynamicShape, MakeValue(false), cnode);
  if (output_dtypes.size() != output_shapes.size()) {
    MS_LOG(EXCEPTION) << " output_dtypes size should equal to output_shapes size";
  }
  AnfAlgo::SetOutputInferTypeAndShape(output_dtypes, output_shapes, cnode.get());
  // set execution order
  std::vector<CNodePtr> exe_order = {cnode};
  graph->set_execution_order(exe_order);
  // set graph output
  graph->set_output(cnode);
  graph->SetInputNodes();
  return graph;
}

size_t GetCommonAlignSize(size_t input_size) {
  return (input_size + kMemAlignSize + 31) / kMemAlignSize * kMemAlignSize;
}

std::shared_ptr<session::KernelGraph> ConstructMulKernelGraph(TypeId dtype, size_t total_size) {
  std::vector<TypeId> input_dtypes = {dtype, dtype};
  std::vector<TypeId> output_dtypes = {dtype};
  // obtain input & output shapes
  size_t dtype_size = 1;
  auto iter = type_map.find(dtype);
  if (iter != type_map.end()) {
    dtype_size = iter->second;
  }
  int64_t shape = total_size / dtype_size;
  std::vector<ShapeVector> input_shapes = {{shape}, {1}};
  std::vector<std::vector<size_t>> output_shapes = {{static_cast<size_t>(shape)}};
  // construct single op kernel graph
  auto mul_graph = ConstructGraphBasedOnSingleOp(kMulOpName, input_dtypes, input_shapes, output_dtypes, output_shapes);
  MS_EXCEPTION_IF_NULL(mul_graph);
  return mul_graph;
}

kernel::AddressPtr ObtainKernelInput(float &temp, TypeId dtype, uint8_t *&input2_addr, void *&stream) {
  auto parallel_context = parallel::ParallelContext::GetInstance();
  MS_EXCEPTION_IF_NULL(parallel_context);
  auto device_num = parallel_context->device_num();
  temp = 1.0 / device_num;
  auto value_node_size = 0;
  auto iter = type_map.find(dtype);
  if (iter != type_map.end()) {
    value_node_size = GetCommonAlignSize(iter->second * 1);
  }
  // obtain runtime_instance
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto runtime_instance = device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id);
  MS_EXCEPTION_IF_NULL(runtime_instance);
  input2_addr = runtime_instance->MallocCommunicationMemFromMemPool(value_node_size);
  auto ret = rtMemcpyAsync(input2_addr, value_node_size, &temp, iter->second, RT_MEMCPY_HOST_TO_DEVICE, stream);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "launch rtMemcpyAsync failed, ret:" << ret;
  }
  kernel::AddressPtr input2 = std::make_shared<kernel::Address>();
  input2->addr = input2_addr;
  input2->size = value_node_size;
  return input2;
}

AddressPtrList ObtainKernelOutputs(const std::vector<size_t> &output_list, uint8_t *&output_addr) {
  AddressPtrList kernel_outputs;
  // obtain runtime_instance
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto runtime_instance = device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id);
  MS_EXCEPTION_IF_NULL(runtime_instance);
  for (size_t i = 0; i < output_list.size(); ++i) {
    auto output_size = GetCommonAlignSize(output_list[i]);
    output_addr = runtime_instance->MallocCommunicationMemFromMemPool(output_size);
    kernel::AddressPtr output = std::make_shared<kernel::Address>();
    MS_EXCEPTION_IF_NULL(output);
    output->addr = output_addr;
    MS_EXCEPTION_IF_NULL(output->addr);
    output->size = output_size;
    kernel_outputs.emplace_back(output);
  }
  return kernel_outputs;
}

constexpr int mul_input_size = 2;
constexpr int mul_output_size = 1;
}  // namespace

void AscendBucket::LaunchSingleOpMul() {
  // construct mul kernel graph
  auto mul_graph = ConstructMulKernelGraph(tensor_type_list_[0], total_size_);
  // kernel select
  auto status = device::ascend::SelectKernelInfo(mul_graph->execution_order()[0]);
  if (status == ascend::kNoMatched) {
    MS_LOG(ERROR) << "cnode name : " << mul_graph->execution_order()[0]->fullname_with_scope()
                  << " kernel select failed";
  }
  // kernel build
  device::ascend::KernelBuild(mul_graph->execution_order());
  // obtain kernel_mod
  auto kernel_mod = AnfAlgo::GetKernelMod(mul_graph->execution_order()[0]);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  // obtain kernel inputs
  if (kernel_mod->GetInputSizeList().size() != mul_input_size) {
    MS_LOG(ERROR) << "kernel_inputs should have two inputs";
  }
  AddressPtrList kernel_inputs;
  kernel::AddressPtr input1 = std::make_shared<kernel::Address>();
  input1->addr = ar_output_addr_;
  input1->size = total_size_;
  kernel_inputs.push_back(input1);

  auto input2 = ObtainKernelInput(temp, tensor_type_list_[0], mul_value_node_ptr, stream_);
  kernel_inputs.push_back(input2);
  // obtain kernel outputs
  auto output_list = kernel_mod->GetOutputSizeList();
  if (output_list.size() != mul_output_size) {
    MS_LOG(ERROR) << "kernel_outputs should have one output";
  }
  auto kernel_outputs = ObtainKernelOutputs(output_list, mul_output_ptr);
  // obtain kernel workspaces
  AddressPtrList kernel_workspaces;
  // launch
  auto ret_status = kernel_mod->Launch(kernel_inputs, kernel_workspaces, kernel_outputs, stream_);
  if (!ret_status) {
    MS_LOG(ERROR) << "Launch mul kernel failed.";
  }
  // store output tensor addr
  auto tensor_output = static_cast<uint8_t *>(kernel_outputs[0]->addr);
  for (size_t i = 0; i < bucket_size_; ++i) {
    new_tensor_output_addrs_.emplace_back(tensor_output);
    tensor_output += align_size_list[i];
  }
}

void AscendBucket::AllocateAllReduceAddr() {
  // Check bucket is full
  if (grad_tensor_list_.size() != bucket_size_) {
    MS_LOG(EXCEPTION) << "grad tensor list size:" << grad_tensor_list_.size()
                      << " is not equal to bucket size:" << bucket_size_;
  }

  auto total_size = 0;
  std::vector<size_t> origin_size_list;
  for (auto &tensor : grad_tensor_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    tensor_type_list_.emplace_back(tensor->data_type());
    DeviceAddressPtr device_address = std::dynamic_pointer_cast<DeviceAddress>(tensor->device_address());
    auto origin_size = device_address->GetSize();
    auto align_size = MemoryManager::GetCommonAlignSize(origin_size);
    origin_size_list.emplace_back(origin_size);
    align_size_list.emplace_back(align_size);
    total_size += align_size;
    memcpy_input_addrs_.emplace_back(std::make_shared<kernel::Address>(
      static_cast<uint8_t *>(device_address->GetMutablePtr()), device_address->GetSize()));
  }

  total_size_ = total_size;

  auto runtime_instance = device::KernelRuntimeManager::Instance().GetCurrentKernelRuntime();
  MS_EXCEPTION_IF_NULL(runtime_instance);
  // AllReduce input output addr need to clear zero
  ar_input_addr_ = runtime_instance->MallocCommunicationMemFromMemPool(total_size);
  ar_output_addr_ = runtime_instance->MallocCommunicationMemFromMemPool(total_size);

  // generate memecpy output addr
  uint8_t *memcpy_output = ar_input_addr_;
  for (size_t i = 0; i < bucket_size_; ++i) {
    memcpy_output_addrs_.emplace_back(std::make_shared<kernel::Address>(memcpy_output, origin_size_list[i]));
    memcpy_output += align_size_list[i];
  }
}

AscendBucket::~AscendBucket() {}

void AscendBucket::FreeDeviceMem(void *dev_ptr) { AscendMemoryPool::GetInstance().FreeTensorMem(dev_ptr); }

void AscendBucket::FreeAllDeviceMem() {
  if (ar_input_addr_ != nullptr) {
    uint8_t *origin_dev_addr = ar_input_addr_ - kMemAlignSize;
    FreeDeviceMem(origin_dev_addr);
    ar_input_addr_ = nullptr;
  }
  if (ar_output_addr_ != nullptr) {
    uint8_t *origin_dev_addr = ar_output_addr_ - kMemAlignSize;
    FreeDeviceMem(origin_dev_addr);
    ar_output_addr_ = nullptr;
  }
  // clear mul input and output device memory
  if (mul_value_node_ptr != nullptr) {
    uint8_t *origin_value_node_addr = mul_value_node_ptr - kMemAlignSize;
    FreeDeviceMem(origin_value_node_addr);
    origin_value_node_addr = nullptr;
  }
  if (mul_output_ptr != nullptr) {
    uint8_t *origin_output_addr = mul_output_ptr - kMemAlignSize;
    FreeDeviceMem(origin_output_addr);
    origin_output_addr = nullptr;
  }
}

void AscendBucket::CopyTensorToContiguousMemory() {
  // Clean input addr
  CHECK_ASCEND_RT_WITH_EXCEPTION(rtMemsetAsync(ar_input_addr_, total_size_, 0, total_size_, compute_stream_),
                                 "Call rtMemsetAsync failed");

  for (size_t i = 0; i < bucket_size_; ++i) {
    MS_EXCEPTION_IF_NULL(memcpy_input_addrs_[i]);
    MS_EXCEPTION_IF_NULL(memcpy_output_addrs_[i]);
    MS_LOG(DEBUG) << "MemcpyAsync dst size:" << memcpy_output_addrs_[i]->size
                  << " src size:" << memcpy_input_addrs_[i]->size;
    if (memcpy_output_addrs_[i]->size < memcpy_input_addrs_[i]->size) {
      MS_LOG(EXCEPTION) << "rtMemcpyAsync dst size < src size";
    }

    CHECK_ASCEND_RT_WITH_EXCEPTION(
      rtMemcpyAsync(memcpy_output_addrs_[i]->addr, memcpy_output_addrs_[i]->size, memcpy_input_addrs_[i]->addr,
                    memcpy_input_addrs_[i]->size, RT_MEMCPY_DEVICE_TO_DEVICE, compute_stream_),
      "Call rtMemcpyAsync failed");
  }
}

void AscendBucket::LaunchAllReduce() {
  if (tensor_type_list_.empty()) {
    MS_LOG(EXCEPTION) << "No tesnor type found";
  }

  // AllReduce inputs data type should be same
  auto type = tensor_type_list_[0];
  if (std::any_of(tensor_type_list_.begin(), tensor_type_list_.end(),
                  [&type](TypeId tensor_type) { return type != tensor_type; })) {
    MS_LOG(EXCEPTION) << "allreduce input have different dtype";
  }

  auto iter = CONST_OP_HCOM_DATA_TYPE_MAP.find(type);
  if (iter == CONST_OP_HCOM_DATA_TYPE_MAP.end()) {
    MS_LOG(EXCEPTION) << "unknown data type:" << type;
  }
  uint32_t type_size;
  if (!HcomUtil::GetHcomTypeSize(iter->second, &type_size)) {
    MS_LOG(EXCEPTION) << "get hcom type size fialed";
  }

  if (type_size == 0 || total_size_ % type_size != 0) {
    MS_LOG(EXCEPTION) << "Total_size[" << total_size_ << "],Type_size[" << type_size << "] != 0, fail!";
  }
  auto hccl_count = total_size_ / type_size;

  HcclReduceOp op_type = HcclReduceOp::HCCL_REDUCE_SUM;
  auto hccl_result = HcclAllReduce(ar_input_addr_, ar_output_addr_, hccl_count, iter->second, op_type,
                                   kernel::HcclContext::GetInstance().hccl_comm(), stream_);
  if (hccl_result != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "HcclAllReduce faled, ret:" << hccl_result;
  }
}

void AscendBucket::Init() {
  pre_event_ = std::make_shared<AscendEvent>();
  post_event_ = std::make_shared<AscendEvent>();

  auto kernel_runtime = KernelRuntimeManager::Instance().GetCurrentKernelRuntime();
  MS_EXCEPTION_IF_NULL(kernel_runtime);
  compute_stream_ = kernel_runtime->compute_stream();
  stream_ = kernel_runtime->communication_stream();

  MS_EXCEPTION_IF_NULL(pre_event_);
  MS_EXCEPTION_IF_NULL(post_event_);
  pre_event_->set_wait_stream(stream_);
  pre_event_->set_record_stream(compute_stream_);
  post_event_->set_wait_stream(compute_stream_);
  post_event_->set_record_stream(stream_);
}
}  // namespace mindspore::device::ascend
