/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/hal/device/dump/kernel_dumper.h"

#include <map>
#include <memory>
#include <string>
#include <algorithm>
#include <limits>
#include "utility"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "utils/convert_utils_base.h"
#include "runtime/dev.h"
#include "runtime/mem.h"
#include "acl/acl_rt.h"
#include "runtime/kernel.h"
#include "runtime/rt_model.h"
#include "plugin/device/ascend/hal/device/ge_types_convert.h"
#include "proto/op_mapping_info.pb.h"
#include "include/common/utils/comm_manager.h"
#include "utils/ms_context.h"
#ifndef ENABLE_SECURITY
#include "debug/data_dump/dump_json_parser.h"
#include "plugin/device/ascend/hal/device/dump/utils.h"
#endif
#ifdef ENABLE_DEBUGGER
#include "debug/debugger/debugger.h"
#endif

namespace mindspore {
namespace device {
namespace ascend {
KernelDumper::~KernelDumper() {
  ReleaseDevMem(&dev_load_mem_);
  ReleaseDevMem(&dev_unload_mem_);
  ReleaseDevMem(&op_debug_buffer_addr_);
  ReleaseDevMem(&op_debug_dump_args_);
}

void KernelDumper::initialize() {
  if (intialed_) {
    MS_LOG(INFO) << "[DataDump] already initialized, no need to do it again.";
    return;
  }
  MS_LOG(INFO) << "[DataDump] initialize start.";
  initialed_ = true;
  op_debug_mode_ = DumpJsonParser::GetInstance().op_debug_mode();
  net_name_ = DumpJsonParser::GetInstance().net_name();
  iteration_ = DumpJsonParser::GetInstance().iteration_string();
  if (iteration_ == "all") {
  iteration_ = "0-" + std::to_string(ULONG_MAX);
  }
  uint32_t rank_id = 0;
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto env_rank_id = common::GetEnv("RANK_ID");
  if (ms_context->get_param<bool>(MS_CTX_ENABLE_HCCL) && !env_rank_id.empty()) {
    // get actual rank id if it's distribution training case.
    if (!CommManager::GetInstance().GetRankID(kHcclWorldGroup, &rank_id)) {
      MS_LOG(INFO) << "Failed to get rank id.";
    }
  }
  dump_path_ = "/" + dump_path_ + "/rank_" + std::to_string(rank_id) + "/";
  MS_LOG(INFO) << "[DataDump] dump_path: " << dump_path_;  
  uint32_t op_debug_mode = DumpJsonParser::GetInstance().op_debug_mode();
  auto iter = kOverflowModeStr.find(op_debug_mode);
  if (iter == kOverflowModeStr.end()) {
    MS_LOG(EXCEPTION) << "Invalid op debug mode " << op_debug_mode;
  }
  MS_LOG(INFO) << "[DataDump] Op debug mode is " << iter->second;
  if (op_debug_mode != kNoOverflow) {
    is_op_debug_ = true;;
  }
  MS_LOG(INFO) << "[DataDump] initialize end.";
}

#ifndef ENABLE_SECURITY
void KernelDumper::LoadDumpInfo(const rtStream_t stream, const CNodePtr &kernel, const vector<AddressPtr> &inputs,
           const vector<AddressPtr> &workspace, const vector<AddressPtr> &outputs) {
  MS_LOG(INFO) << "[DataDump] LoadDumpInfo start";
  MS_EXCEPTION_IF_NULL(kernel);
  aicpu::dump::OpMappingInfo dump_info;
  if (is_op_debug_) {
    SetOpDebugMappingInfo(NOT_NULL(&dump_info), debug_task_id_, debug_stream_id_, op_debug_dump_args_);
  }
  SetOpMappingInfo(NOT_NULL(&dump_info), kernel);

    MS_EXCEPTION_IF_NULL(kernel);
    if (!KernelNeedDump(kernel)) {
      continue;
    }
    if (common::AnfAlgo::IsNonTaskOp(kernel)) {
      MS_LOG(INFO) << "[DataDump] kernel [" << kernel->UniqueName() << "] is a non-task node, skip dump.";
      continue;
    }
    MS_LOG(INFO) << "[DataDump] LoadDumpInfo kernel:" << kernel->UniqueName();
    // (void)dump_kernel_names_.emplace_back(kernel_->UniqueName());
    DumpJsonParser::GetInstance().MatchKernel(kernel->fullname_with_scope());

    aicpu::dump::Task task;
    // 可能需要根据ConstructDumpTask接口修改
    ConstructDumpTask(NOT_NULL(kernel), NOT_NULL(&task));
    MS_EXCEPTION_IF_NULL(dump_info.mutable_task());
    dump_info.mutable_task()->Add(std::move(task));

  RtLoadDumpData(dump_info, &dev_load_mem_);
  load_flag_ = true;
  // graph id may changed in Unload
  graph_id_ = AnfAlgo::GetGraphId(kernel.get());
  MS_LOG(INFO) << "[DataDump] LoadDumpInfo end";
}

// Done.
void KernelDumper::SetOpMappingInfo(NotNull<aicpu::dump::OpMappingInfo *> dump_info, const CNodePtr &kernel) const {
  MS_LOG(INFO) << "SetOpMappinglnfo Start.";
  MS_EXCEPTION_IF_NULL(kernel);
  dump_info->set_dump_path(dump_path_);
  MS_LOG(INFO) << "[DataDump] dump_path: " << dump_path_;

  dump_info->set_model_name(net_name_);
  MS_LOG(INFO) << "[DataDump] model_name: " << net_name_;
  dump_info->set_dump_step(iteration_);
  MS_LOG(INFO) << "[DataDump] dump_step: " << iteration_;

  auto graph_id = AnfAlgo::GetGraphId(kernel.get());
  dump_info->set_model_id(graph_id);
  dump_info->set_flag(kAicpuLoadFlag);
  dump_info->set_step_id_addr(reinterpret_cast<uint64_t>(global_step_));
  dump_info->set_loop_cond_addr(reinterpret_cast<uint64_t>(loop_cond_));
  dump_info->set_iterations_per_loop_addr(reinterpret_cast<uint64_t>(steps_per_epoch_));
  rtGetTaskIdAndStreamID(&task_id_, &stream_id_)
  dump_info.set_task_id(task_id_);
  dump_info.set_stream_id(stream_id_);
  MS_LOG(INFO) << "SetOpMappinglnfo End.";
}

// 对外接口，设置global_step等。
void KernelDumper::SetLoopCond(const uint64_t global_step, const uint64_t steps_per_epoch, const uint64_t loop_cond) {
  global_step_ = global_step;
  steps_per_epoch_ = steps_per_epoch;
  loop_cond_ = loop_cond;
}
#endif

//Done
void KernelDumper::UnloadDumpInfo(const CNodePtr &kernel) {
  if (!load_flag_) {
    MS_LOG(WARNING) << "[DataDump] Load not success, no need to unload";
    return;
  }
  MS_LOG(INFO) << "[DataDump] UnloadDumpInfo start. graphId:" << graph_id_;

  aicpu::dump::OpMappingInfo op_mapping_info;
  op_mapping_info.set_model_id(graph_id_);
  op_mapping_info.set_flag(kAicpuUnloadFlag);

  aicpu::dump::Task task;
  task.set_task_id(task_id_);
  MS_EXCEPTION_IF_NULL(op_mapping_info.mutable_task());
  op_mapping_info.mutable_task()->Add(std::move(task));

  RtLoadDumpData(op_mapping_info, &dev_unload_mem_);
}

// TO DO
void KernelDumper::ConstructDumpTask(NotNull<const CNodePtr &> kernel, NotNull<aicpu::dump::Task *> dump_task) const {
  dump_task->set_end_graph(false);
  auto task_id = std::get<kTupleTaskId>(*iter->second);
  auto stream_id = std::get<kTupleStreamId>(*iter->second);
#ifndef ENABLE_SECURITY
  auto args = std::get<kTupleArgs>(*iter->second);
#endif
  MS_LOG(INFO) << "[DataDump] Get runtime info task_id:" << task_id << " stream_id:" << stream_id;

  dump_task->set_task_id(task_id);
  dump_task->set_stream_id(stream_id);
  MS_EXCEPTION_IF_NULL(dump_task->mutable_op());
  dump_task->mutable_op()->set_op_name(kernel->fullname_with_scope());
  dump_task->mutable_op()->set_op_type(common::AnfAlgo::GetCNodeName(kernel.get()));

#ifndef ENABLE_SECURITY
// 需要重写，args 需要理清楚。
  DumpKernelOutput(kernel, args, dump_task);
  DumpKernelInput(kernel, args, dump_task);
#endif
}

void SetDumpShape(const ShapeVector &ms_shape, NotNull<aicpu::dump::Shape *> dump_shape) {
  for (auto &dim : ms_shape) {
    dump_shape->add_dim(dim);
  }
}

#ifndef ENABLE_SECURITY
// TO DO
void KernelDumper::DumpKernelOutput(const CNodePtr &kernel, void *args, NotNull<aicpu::dump::Task *> task) {
  if (!DumpJsonParser::GetInstance().OutputNeedDump()) {
    MS_LOG(INFO) << "Skip dump output";
    return;
  }
  MS_EXCEPTION_IF_NULL(kernel);
  if (HasAbstractMonad(kernel)) {
    MS_LOG(WARNING) << "Skip Monad node output:" << kernel->fullname_with_scope();
    return;
  }
  MS_LOG(INFO) << "[DataDump] DumpKernelOutput start. Kernel:" << kernel->fullname_with_scope();
  auto input_size = common::AnfAlgo::GetInputTensorNum(kernel);
  auto output_size = common::AnfAlgo::GetOutputTensorNum(kernel);
  uint64_t offset = sizeof(void *) * input_size;
  for (size_t i = 0; i < output_size; ++i) {
    auto data_type = AnfAlgo::GetOutputDeviceDataType(kernel, i);
    auto output_format = AnfAlgo::GetOutputFormat(kernel, i);
    auto output_shape = AnfAlgo::GetOutputDeviceShape(kernel, i);
    auto output_origin_shape = common::AnfAlgo::GetOutputInferShape(kernel, i);

    aicpu::dump::Output output;
    output.set_data_type(static_cast<int>(GeTypesConvert::GetGeDataType(data_type)));
    output.set_format(static_cast<int>(GeTypesConvert::GetGeFormat(output_format, output_shape.size())));
    SetDumpShape(output_shape, NOT_NULL(output.mutable_shape()));
    SetDumpShape(output_origin_shape, NOT_NULL(output.mutable_origin_shape()));

    output.set_original_output_format(
      static_cast<int>(GeTypesConvert::GetGeFormat(output_format, output_shape.size())));
    output.set_address(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(args)) + offset);
    // device address data size
    auto address = AnfAlgo::GetOutputAddr(kernel, i);
    MS_EXCEPTION_IF_NULL(address);
    output.set_size(address->GetSize());
    MS_LOG(INFO) << "[DataDump] output " << i << " address size:" << output.size();
    MS_EXCEPTION_IF_NULL(task->mutable_output());
    task->mutable_output()->Add(std::move(output));
    offset = SizetAddWithOverflowCheck(offset, sizeof(void *));
  }
}

//TO DO
void KernelDumper::DumpKernelInput(const CNodePtr &kernel, void *args, NotNull<aicpu::dump::Task *> task) {
  if (!DumpJsonParser::GetInstance().InputNeedDump()) {
    MS_LOG(INFO) << "Skip dump input";
    return;
  }
  MS_EXCEPTION_IF_NULL(kernel);
  if (common::AnfAlgo::IsNodeInputContainMonad(kernel)) {
    MS_LOG(WARNING) << "Skip Monad node:" << kernel->fullname_with_scope();
    return;
  }
  MS_LOG(INFO) << "[DataDump] DumpKernelInput start. Kernel:" << kernel->fullname_with_scope();
  auto input_size = common::AnfAlgo::GetInputTensorNum(kernel);
  uint64_t offset = 0;
  for (size_t i = 0; i < input_size; ++i) {
    auto real_index = AnfAlgo::GetInputGraphIdxByKernelIdx(kernel, i);
    if (common::AnfAlgo::IsNoneInput(kernel, real_index)) {
      continue;
    }
    aicpu::dump::Input input;
    auto input_node_with_index = common::AnfAlgo::GetPrevNodeOutput(kernel, real_index);
    auto input_node = input_node_with_index.first;
    auto input_index = input_node_with_index.second;
    std::string output_format = AnfAlgo::GetOutputFormat(input_node, input_index);
    auto output_type = AnfAlgo::GetOutputDeviceDataType(input_node, input_index);
    if (output_type == kTypeUnknown) {
      MS_LOG(WARNING) << "[DataDump] It is not suggested to use a lonely weight parameter as the output of graph";
      output_type = common::AnfAlgo::GetOutputInferDataType(input_node, input_index);
    }
    auto output_shape = AnfAlgo::GetOutputDeviceShape(input_node, input_index);
    auto output_origin_shape = common::AnfAlgo::GetOutputInferShape(input_node, input_index);

    input.set_data_type(static_cast<int>(GeTypesConvert::GetGeDataType(output_type)));
    input.set_format(static_cast<int>(GeTypesConvert::GetGeFormat(output_format, output_shape.size())));
    SetDumpShape(output_shape, NOT_NULL(input.mutable_shape()));
    SetDumpShape(output_origin_shape, NOT_NULL(input.mutable_origin_shape()));

    input.set_address(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(args)) + offset);
    // device  address data size
    auto address = AnfAlgo::GetPrevNodeOutputAddr(kernel, real_index);
    MS_EXCEPTION_IF_NULL(address);
    input.set_size(address->GetSize());
    MS_LOG(INFO) << "[DataDump] input " << i << " address size:" << input.size();
    MS_EXCEPTION_IF_NULL(task->mutable_input());
    task->mutable_input()->Add(std::move(input));
    offset = SizetAddWithOverflowCheck(offset, sizeof(void *));
  }
}
#endif

std::string KernelDumper::StripUniqueId(const std::string node_name) {
  size_t last_underscore = node_name.find_last_of('_');
  std::string stripped_node_name;
  if (last_underscore == string::npos) {
    MS_LOG(ERROR) << "Could not strip unique ID from " << node_name;
    stripped_node_name = node_name;
  } else {
    stripped_node_name = node_name.substr(0, last_underscore);
  }
  return stripped_node_name;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
