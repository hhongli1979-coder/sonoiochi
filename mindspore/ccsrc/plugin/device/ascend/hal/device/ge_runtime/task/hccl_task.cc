/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/device/ge_runtime/task/hccl_task.h"
#include <algorithm>
#include "plugin/device/ascend/hal/device/ge_runtime/task/task_factory.h"
#include "common/opskernel/ops_kernel_info_store.h"
#include "common/opskernel/ge_task_info.h"
#include "runtime/mem.h"
#include <fstream>
#include "include/common/utils/comm_manager.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "aicpu/common/aicpu_task_struct.h"
#include "graphengine/metadef/inc/graph/def_types.h"
#include "debug/data_dump/dump_json_parser.h"
#include "hccl/hccl_types.h"

#include "acl/acl_rt.h"
#include "runtime/kernel.h"
#include "runtime/rt_model.h"
#include "proto/ge_dtype.pb.h"
#include "proto/op_mapping_info.pb.h"
#include "plugin/device/ascend/hal/device/ge_types_convert.h"
#include "include/common/utils/comm_manager.h"
#include "utils/ms_context.h"
#include <vector>

#include "runtime/mem.h"
#include "hccl/hccl_types.h"

namespace {
void SetDumpShape(const ShapeVector &ms_shape, aicpu::dump::Shape *dump_shape) {
  for (auto &dim : ms_shape) {
    dump_shape->add_dim(dim);
  }
}
}  // namespace

static constexpr auto kCurLoopCountName = "current_loop_count";
static constexpr auto kCurEpochCountName = "current_epoch_count";
static constexpr auto kConstLoopNumInEpochName = "const_loop_num_in_epoch";

namespace mindspore::ge::model_runner {
std::map<rtModel_t, std::map<uint32_t, std::vector<std::weak_ptr<HcclTask::StreamGuard>>>>
  HcclTask::model_stream_mapping_;
std::mutex HcclTask::model_stream_mapping_mutex_;

HcclTask::HcclTask(const ModelContext &model_context, const std::shared_ptr<HcclTaskInfo> &task_info)
    : TaskRepeater<HcclTaskInfo>(model_context, task_info),
      task_info_(task_info),
      stream_(nullptr),
      workspace_mem_(nullptr),
      rt_model_handle_(nullptr),
      priority_(0),
      secondary_stream_list_() {
  MS_EXCEPTION_IF_NULL(task_info_);

  priority_ = model_context.priority();
  rt_model_handle_ = model_context.rt_model_handle();
  auto stream_list = model_context.stream_list();
  if (stream_list.size() == 1) {
    stream_ = stream_list[0];
  } else if (stream_list.size() > task_info_->stream_id()) {
    stream_ = stream_list[task_info_->stream_id()];
  } else {
    MS_LOG(EXCEPTION) << "Index: " << task_info_->stream_id() << " >= stream_list.size(): " << stream_list.size();
  }
}

// HcclTask::~HcclTask() {}
HcclTask::~HcclTask() {
  if (proto_dev_mem_ != nullptr) {
    (void)rtFree(proto_dev_mem_);
    proto_dev_mem_ = nullptr;
  }
  if (proto_size_dev_mem_ != nullptr) {
    (void)rtFree(proto_size_dev_mem_);
    proto_size_dev_mem_ = nullptr;
  }
}

void HcclTask::Distribute() {
  // Ops kernel info store
  // Get privateDef and opsKernelStorePtr
  MS_LOG(INFO) << "Distribute hccl task start.";
  MS_EXCEPTION_IF_NULL(task_info_);
  void *ops_kernel_store = task_info_->ops_kernel_store();
  ::ge::OpsKernelInfoStore *ops_kernel_info_store = static_cast<::ge::OpsKernelInfoStore *>(ops_kernel_store);
  MS_EXCEPTION_IF_NULL(ops_kernel_info_store);

  char *private_def = reinterpret_cast<char *>(const_cast<char unsigned *>(task_info_->private_def().data()));
  auto private_def_len = static_cast<uint32_t>(task_info_->private_def().size());
  MS_LOG(INFO) << "The first address of the custom info, privateDef= " << private_def;
  SetSecondaryStream();

  if (task_info_->workspace_size() > 0) {
    workspace_mem_ = task_info_->workspace_addr();
  }

  ::ge::GETaskInfo ge_task;
  static uint32_t task_id = 0;
  ge_task.id = task_id++;
  ge_task.type = static_cast<uint16_t>(RT_MODEL_TASK_HCCL);
  ge_task.stream = stream_;

  ge_task.kernelHcclInfo = std::vector<::ge::GETaskKernelHcclInfo>(1);
  ge_task.kernelHcclInfo[0].hccl_type = task_info_->hccl_type();
  ge_task.kernelHcclInfo[0].inputDataAddr = task_info_->input_data_addr();
  ge_task.kernelHcclInfo[0].outputDataAddr = task_info_->output_data_addr();
  ge_task.kernelHcclInfo[0].workSpaceAddr = workspace_mem_;
  ge_task.kernelHcclInfo[0].workSpaceMemSize = static_cast<uint64_t>(task_info_->workspace_size());
  ge_task.kernelHcclInfo[0].count = task_info_->count();
  ge_task.kernelHcclInfo[0].dataType = static_cast<int32_t>(task_info_->data_type());
  ge_task.kernelHcclInfo[0].opType = static_cast<int32_t>(task_info_->op_type());
  ge_task.kernelHcclInfo[0].rootId = task_info_->root_id();
  if (!task_info_->global_workspace_addr().empty()) {
    ge_task.kernelHcclInfo[0].global_workspace_addr = task_info_->global_workspace_addr();
  }

  // Get args
  std::vector<void *> tensor_device_addrs = {task_info_->input_data_addr(), task_info_->output_data_addr(),
                                             workspace_mem_};
  size_t args_size = static_cast<uint32_t>(tensor_device_addrs.size() * sizeof(void *));
  rtError_t rt_ret = rtMalloc(&args_, args_size, RT_MEMORY_HBM, 0);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtMalloc failed, ret: " << rt_ret << " mem size " << args_size;
  }

  std::vector<rtStream_t> secondary_stream_list;
  std::transform(secondary_stream_list_.begin(), secondary_stream_list_.end(),
                 std::back_inserter(secondary_stream_list),
                 [](const std::shared_ptr<StreamGuard> &stream) -> rtStream_t { return stream->GetStream(); });
  ge_task.kernelHcclInfo[0].hcclStreamList = secondary_stream_list;

  ge_task.privateDef = private_def;
  ge_task.privateDefLen = private_def_len;
  ge_task.opsKernelStorePtr = ops_kernel_store;

  MS_LOG(INFO) << "Begin to call function LoadTask in hccl. " << task_info_->op_name();
  auto result = ops_kernel_info_store->LoadTask(ge_task);
  // tagHcclResult::HCCL_SUCCESS is 0
  if (result != 0) {
    MS_LOG(EXCEPTION) << "davinci_model : load task fail, return ret: " << result;
  }

  if (!DumpJsonParser::GetInstance().async_dump_enabled()) {
    MS_LOG(INFO) << "Async dump is not enabled, no need to insert dump op for hccl task.";
    return;
  }
  // delete the number in op_name after '_'
  auto ori_name = task_info_->op_name();
  auto i = ori_name.rfind("_");
  auto op_name = ori_name.substr(0, i);
  if (!DumpJsonParser::GetInstance().NeedDump(op_name)) {
    MS_LOG(INFO) << "OP: " << op_name << " is not in kernels, no need to dump.";
    return;
  }
  // Set dump settings
  aicpu::dump::OpMappingInfo dump_info_obj;
  aicpu::dump::OpMappingInfo* dump_info = &dump_info_obj;
  // SetOpMappingInfo(NOT_NULL(&dump_info_hccl));
  MS_LOG(INFO) << "SetOpMappinglnfo Start.";
//  MS_EXCEPTION_IF_NULL(kernel_graph_);
  auto dump_path = DumpJsonParser::GetInstance().path();
  std::string net_name = DumpJsonParser::GetInstance().net_name();
  std::string iteration = DumpJsonParser::GetInstance().iteration_string();

  if (dump_path.empty()) {
    MS_LOG(EXCEPTION) << "Dump path invalid";
  }
  uint32_t graph_id = 0;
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
  dump_info->set_dump_path("/" + dump_path + "/rank_" + std::to_string(rank_id) + "/");
  MS_LOG(INFO) << "[DataDump] dump_path: " << dump_path;

  dump_info->set_model_name(net_name);
  MS_LOG(INFO) << "[DataDump] model_name: " << net_name;

  MS_LOG(INFO) << "[DataDump] iteration_pre: " << iteration;
  if (iteration == "all") {
    iteration = "0-" + std::to_string(ULONG_MAX);
  }
  MS_LOG(INFO) << "[DataDump] iteration_post: " << iteration;
  dump_info->set_dump_step(iteration);

  dump_info->set_model_id(graph_id);
  dump_info->set_flag(0);
  auto input_ctrl_tensors = task_info_->device_loop_control_tensors();
  constexpr size_t kLoopSinkCtrlTensorNum = 5;  // cur step, next step, cur epoch, one, steps per epoch
  bool valid_ctrl_tensors = input_ctrl_tensors.size() >= kLoopSinkCtrlTensorNum;
  if (!valid_ctrl_tensors) {
    MS_LOG(INFO) << "[DataDump] input_ctrl_tensors not valid.";
    return;
  }
  const auto &current_step_tensor = input_ctrl_tensors[kCurLoopCountName];
  const auto &current_epoch_tensor = input_ctrl_tensors[kCurEpochCountName];
  const auto &steps_per_epoch_tensor = input_ctrl_tensors[kConstLoopNumInEpochName];

  MS_EXCEPTION_IF_NULL(current_step_tensor);
  MS_EXCEPTION_IF_NULL(current_epoch_tensor);
  MS_EXCEPTION_IF_NULL(steps_per_epoch_tensor);
  MS_EXCEPTION_IF_NULL(current_step_tensor->device_address());
  MS_EXCEPTION_IF_NULL(current_epoch_tensor->device_address());
  MS_EXCEPTION_IF_NULL(steps_per_epoch_tensor->device_address());

  void *current_step = current_step_tensor->device_address()->GetMutablePtr();
  void *current_epoch = current_epoch_tensor->device_address()->GetMutablePtr();
  void *steps_per_epoch = steps_per_epoch_tensor->device_address()->GetMutablePtr();

  if (current_epoch != nullptr && current_step != nullptr && steps_per_epoch != nullptr) {
    dump_info->set_step_id_addr(reinterpret_cast<uint64_t>(current_epoch));
    dump_info->set_loop_cond_addr(reinterpret_cast<uint64_t>(current_step));
    dump_info->set_iterations_per_loop_addr(reinterpret_cast<uint64_t>(steps_per_epoch));
  } else {
    MS_LOG(INFO) << "Invalid ctrl tensor device address";
  }
  MS_LOG(INFO) << "SetOpMappinglnfo End.";
  aicpu::dump::Task dump_task_obj;
  aicpu::dump::Task *dump_task = &dump_task_obj;
  // ConstructDumpTask(NOT_NULL(kernel), NOT_NULL(&task));
  dump_task->set_end_graph(false);
  auto stream_id = task_info_->stream_id();
  MS_LOG(INFO) << "[DataDump] Get runtime info task_id:" << task_id << " stream_id:" << stream_id;

//  dump_task->set_task_id(task_id);
//  dump_task->set_stream_id(stream_id);
  uint32_t task_id_rt = 0;
  uint32_t stream_id_rt = 0;
  rtGetTaskIdAndStreamID(&task_id_rt, &stream_id_rt);
  MS_LOG(INFO) << "[DataDump] Get from rtGetTaskIdAndStreamID, task_id:" << task_id_rt << " stream_id:" << stream_id_rt;
  dump_task->set_task_id(task_id_rt);
  dump_task->set_stream_id(stream_id_rt);
  MS_EXCEPTION_IF_NULL(dump_task->mutable_op());

  dump_task->mutable_op()->set_op_name(op_name);
  MS_LOG(INFO) << "SET_OP_NAME TO: " << op_name;
  // dump_task->mutable_op()->set_op_type(task_info_->op_type());
  i = ori_name.find("-");
  auto op_type = ori_name.substr(0, i);
  MS_LOG(INFO) << "SET_OP_TYPE TO: " << op_type;
  MS_LOG(INFO) << "hccl_type: " << task_info_->hccl_type();
  dump_task->mutable_op()->set_op_type(op_type);
#ifndef ENABLE_SECURITY
  // DumpKernelOutput(kernel, args, dump_task);
  if (!DumpJsonParser::GetInstance().OutputNeedDump()) {
    MS_LOG(INFO) << "Skip dump output";
  } else {
    MS_LOG(INFO) << "[DataDump] DumpKernelOutput start.";
    // TO DO. (Get input size and output size and shape from task_info_)
//    auto input_size = common::AnfAlgo::GetInputTensorNum(kernel);
//    auto output_size = AnfAlgo::GetOutputTensorNum(kernel);
    uint64_t offset = 0;
    auto output_size = task_info_->output_num();
    // device address data size
    auto address = task_info_->output_data_addr();
    MS_EXCEPTION_IF_NULL(address);
    for (size_t i = 0; i < output_size; ++i) {
      aicpu::dump::Output output;
      auto dtype = static_cast<int>(device::ascend::GeTypesConvert::TransHcclDataTypeToGeDataType(task_info_->data_type()));
      output.set_data_type(dtype);
      MS_LOG(INFO) << "SET DATA_TYPE TO: " << output.data_type();
      // output.set_format(static_cast<int>(task_info_->data_format()));
      // auto output_shape = {2, 8};
      auto output_shape = task_info_->hccl_kernel_output_shape_list()[i];
      auto origin_shape = task_info_->hccl_host_output_shape_list()[i];
      SetDumpShape(output_shape, output.mutable_shape());
      SetDumpShape(origin_shape, output.mutable_origin_shape());

//      output.set_original_output_format(
//        static_cast<int>(ge::Format::FORMAT_ND));
      output.set_original_output_format(
        static_cast<int>(device::ascend::GeTypesConvert::GetGeFormat(task_info_->data_format(), output_shape.size())));
      output.set_address(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(address)) + offset);
      MS_LOG(INFO) << "OUTPUT ADDRESS: " << output.address();
      // output.set_size(address->GetSize());
      size_t output_size = task_info_->output_size_list()[i];
      output.set_size(output_size);
      MS_LOG(INFO) << "[DataDump] output size:" << output_size;
      MS_EXCEPTION_IF_NULL(dump_task->mutable_output());
      dump_task->mutable_output()->Add(std::move(output));
      offset = SizetAddWithOverflowCheck(offset, sizeof(void *));
    }
  }

  // DumpKernelInput(kernel, args, dump_task);
  // TO DO.......................
  /* Input is not dumped here.
  if (!DumpJsonParser::GetInstance().InputNeedDump()) {
    MS_LOG(INFO) << "Skip dump input";
  } else {
//  auto input_size = common::AnfAlgo::GetInputTensorNum(kernel);
//  uint64_t offset = 0;
//  for (size_t i = 0; i < input_size; ++i) {
//    auto real_index = AnfAlgo::GetInputGraphIdxByKernelIdx(kernel, i);
//    if (common::AnfAlgo::IsNoneInput(kernel, real_index)) {
//      continue;
//    }
    aicpu::dump::Input input;
    auto input_shape = task_info_->hccl_kernel_input_shape_list()[0];
    auto input_origin_shape = input_shape;
    auto dtype = static_cast<int>(TransHcclDataTypeToGeDataType(task_info_->data_type()));
    input.set_data_type(dtype);
    MS_LOG(INFO) << "SET DATA_TYPE TO: " << input.data_type();
    //input.set_format(static_cast<int>(ge::Format::FORMAT_ND));
    input.set_format(static_cast<int>(device::ascend::GeTypesConvert::GetGeFormat(task_info_->data_format(), input_shape.size())));
    SetDumpShape(input_shape, input.mutable_shape());
    SetDumpShape(input_origin_shape, input.mutable_origin_shape());

    // device  address data size
    auto address = task_info_->input_data_addr();
    MS_EXCEPTION_IF_NULL(address);
    input.set_address(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(address)));
    MS_LOG(INFO) << "INPUT ADDRESS: " << input.address();
    // input.set_size(address->GetSize());
    size_t input_size = task_info_->input_size_list()[0];
    input.set_size(input_size);
    // input.set_size(sizeof(float)*16);
    MS_LOG(INFO) << "[DataDump] input address size:" << input.size();
    MS_EXCEPTION_IF_NULL(dump_task->mutable_input());
    dump_task->mutable_input()->Add(std::move(input));
//    offset = SizetAddWithOverflowCheck(offset, sizeof(void *));
//  }

  }
  */
#endif

  MS_EXCEPTION_IF_NULL(dump_info_obj.mutable_task());
  dump_info_obj.mutable_task()->Add(std::move(dump_task_obj));
//      ExecutorDumpOp(dump_info, stream, proto_dev_mem_, proto_size_dev_mem_);

  std::string proto_msg;
  const size_t proto_size = dump_info_obj.ByteSizeLong();
  const bool ret = dump_info_obj.SerializeToString(&proto_msg);
  if ((!ret) || (proto_size == 0U)) {
    MS_LOG(ERROR) << "[KernelDumper] Protobuf Failed, proto_size is: " << proto_size;
  }
//  std::string proto_json;
//  (void)google::protobuf::util::MessageToJsonString(dump_info_obj, &proto_json);
  rt_ret = rtMalloc(&proto_dev_mem_, proto_size, RT_MEMORY_HBM, 0);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "[KernelDumper] Call rt api rtMalloc failed, ret = " << rt_ret;
  }
//  std::ofstream json_file("/home/maning/scripts/models/official/cv/Alexnet/scripts/proto_json.json");
//  if (!json_file.is_open()) {
//    MS_LOG(ERROR) << "Open json file failed!";
//  }
//  json_file << proto_json;
//  json_file.close();
  rt_ret = rtMemcpy(proto_dev_mem_, proto_size, proto_msg.c_str(), proto_size, RT_MEMCPY_HOST_TO_DEVICE);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "[KernelDumper] Call rtMemcpy failed, ret = " << rt_ret;
  }

  rt_ret = rtMalloc(&proto_size_dev_mem_, sizeof(size_t), RT_MEMORY_HBM, 0);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "[KernelDumper] Call rt api rtMalloc failed, ret = " << rt_ret;
  }
  rt_ret = rtMemcpy(proto_size_dev_mem_, sizeof(size_t), &proto_size, sizeof(size_t), RT_MEMCPY_HOST_TO_DEVICE);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "[KernelDumper] Call rtMemcpy failed, ret = " << rt_ret;
  }

  constexpr uint32_t io_addr_num = 2U;
  constexpr uint32_t args_size2 = sizeof(aicpu::AicpuParamHead) + (io_addr_num * sizeof(uint64_t));
  uint8_t args[args_size2] = {};
  size_t args_pos = 0U;
  aicpu::AicpuParamHead &param_head = *(static_cast<aicpu::AicpuParamHead *>(static_cast<void *>(&args[args_pos])));
  args_pos += sizeof(aicpu::AicpuParamHead);
  param_head.length = args_size2;
  param_head.ioAddrNum = io_addr_num;
  *(static_cast<uint64_t *>(static_cast<void *>(&args[args_pos]))) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(proto_dev_mem_));
  args_pos += sizeof(uint64_t);
  *(static_cast<uint64_t *>(static_cast<void *>(&args[args_pos]))) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(proto_size_dev_mem_));
  rt_ret = rtCpuKernelLaunch(nullptr, "DumpDataInfo",
                             1U,  // blockDim default 1
                             &args[0], args_size2,
                             nullptr,  // no need smDesc
                             stream_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "[KernelDumper] Call rt api rtCpuKernelLaunch Failed, rt_ret = " << rt_ret;
  }
  MS_LOG(ERROR) << "BEFORE RTSTREAMSYNCHRONIZE........................................................";
  // rtStreamSynchronize(stream);
  MS_LOG(INFO) << "SET DUMP SETTINGS FOR HCCL.";

  MS_LOG(INFO) << "Call function LoadTask end.";
}

void HcclTask::SetSecondaryStream() {
  const uint32_t master_stream_id = task_info_->stream_id();
  const int64_t hccl_secondary_stream_num = task_info_->hccl_stream_num();
  std::lock_guard<std::mutex> lock(model_stream_mapping_mutex_);

  // no model, create all secondary stream
  auto model_iter = model_stream_mapping_.find(rt_model_handle_);
  if (model_iter == model_stream_mapping_.end()) {
    MS_LOG(INFO) << "Need to create map for rt_model_handle_: " << rt_model_handle_ << " with new mainstream "
                 << master_stream_id;
    CreateStream(hccl_secondary_stream_num, master_stream_id);
    MS_LOG(INFO) << "Initialize hccl secondary stream success, hccl_secondary_stream_num=" << hccl_secondary_stream_num;
    return;
  }

  // has model, but no secondary stream before, create all secondary stream
  auto &master_secondary_stream_map = model_iter->second;
  auto iter = master_secondary_stream_map.find(master_stream_id);
  if (iter == master_secondary_stream_map.end()) {
    MS_LOG(INFO) << "Need to create secondary stream for " << task_info_->op_name() << " with new mainstream "
                 << master_stream_id;
    CreateStream(hccl_secondary_stream_num, master_stream_id);
    MS_LOG(INFO) << "Initialize hccl secondary stream success, hccl_secondary_stream_num=" << hccl_secondary_stream_num;
    return;
  }

  // has model, has secondary stream, but number is not enough to be reuse
  std::vector<std::weak_ptr<StreamGuard>> &secondary_stream_vec = iter->second;
  if (static_cast<size_t>(hccl_secondary_stream_num) > secondary_stream_vec.size()) {
    size_t created_stream_num = secondary_stream_vec.size();
    auto need_to_create_num = hccl_secondary_stream_num - created_stream_num;
    MS_LOG(INFO) << "Need to reuse " << secondary_stream_vec.size() << " secondary stream and create "
                 << need_to_create_num << " new secondary stream.";
    for (size_t i = 0; i < secondary_stream_vec.size(); ++i) {
      secondary_stream_list_.push_back(GetSecondaryStream(&secondary_stream_vec, i));
    }
    CreateStream(need_to_create_num, master_stream_id);
    MS_LOG(INFO) << "Initialize hccl secondary stream success, hccl_secondary_stream_num=" << hccl_secondary_stream_num;
    return;
  }

  // all can be reuse
  MS_LOG(INFO) << "Number of secondary stream " << hccl_secondary_stream_num << " is enough to be reused.";
  for (int64_t i = 0; i < hccl_secondary_stream_num; ++i) {
    secondary_stream_list_.push_back(GetSecondaryStream(&secondary_stream_vec, i));
  }
  MS_LOG(INFO) << "Initialize hccl secondary stream success, hccl_secondary_stream_num = " << hccl_secondary_stream_num;
}

void HcclTask::CreateStream(int64_t stream_num, int64_t master_stream_id) {
  MS_LOG(INFO) << "Start to create " << stream_num << " hccl secondary stream.";
  for (int64_t i = 0; i < stream_num; ++i) {
    rtStream_t stream = nullptr;
    CreateStream(rt_model_handle_, &stream);
    auto shared_stream = std::make_shared<StreamGuard>(rt_model_handle_, stream);
    SaveHcclSecondaryStream(master_stream_id, shared_stream);
    secondary_stream_list_.push_back(shared_stream);
  }
  MS_LOG(INFO) << "CreateStream success.";
}

void HcclTask::CreateStream(rtModel_t model, rtStream_t *stream) const {
  MS_EXCEPTION_IF_NULL(stream);

  rtError_t rt_ret = rtStreamCreateWithFlags(stream, priority_, RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtEventRecord failed, ret: " << rt_ret;
  }
  // Create secondary stream, inactive by default, activated by hccl
  rt_ret = rtModelBindStream(model, *stream, RT_MODEL_WAIT_ACTIVE_STREAM);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtEventRecord failed, ret: " << rt_ret;
  }
}

void HcclTask::SaveHcclSecondaryStream(int64_t master_stream_id, const std::shared_ptr<StreamGuard> &stream) {
  if (model_stream_mapping_.find(rt_model_handle_) == model_stream_mapping_.end()) {
    model_stream_mapping_.emplace(rt_model_handle_, std::map<uint32_t, std::vector<std::weak_ptr<StreamGuard>>>());
  }
  std::map<uint32_t, std::vector<std::weak_ptr<StreamGuard>>> &master_secondary_stream_map =
    model_stream_mapping_.at(rt_model_handle_);
  master_secondary_stream_map[master_stream_id].emplace_back(stream);
}

HcclTask::StreamGuard::~StreamGuard() {
  rtError_t rt_ret = rtModelUnbindStream(model_, stream_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Call rt api rtModelUnbindStream failed, ret: " << rt_ret;
    return;
  }

  rt_ret = rtStreamDestroy(stream_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Call rt api rtStreamDestroy failed, ret: " << rt_ret;
    return;
  }
}

std::shared_ptr<HcclTask::StreamGuard> HcclTask::GetSecondaryStream(
  std::vector<std::weak_ptr<StreamGuard>> *secondary_streams, size_t index) {
  MS_EXCEPTION_IF_NULL(secondary_streams);
  if (index >= secondary_streams->size()) {
    MS_LOG(EXCEPTION) << "Invalid stream index " << index << ", secondary streams size " << secondary_streams->size();
  }
  auto stream = secondary_streams->at(index).lock();
  if (stream == nullptr) {
    rtStream_t new_stream = nullptr;
    CreateStream(rt_model_handle_, &new_stream);
    stream = std::make_shared<HcclTask::StreamGuard>(rt_model_handle_, new_stream);
    (*secondary_streams)[index] = stream;
  }
  return stream;
}

REGISTER_TASK(TaskInfoType::HCCL, HcclTask, HcclTaskInfo);
}  // namespace mindspore::ge::model_runner
