/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/device/ge_runtime/task/ffts_plus_task.h"

#include <vector>
#include "runtime/mem.h"
#include "acl/acl_rt.h"
#include "runtime/kernel.h"
#include "plugin/device/ascend/hal/device/ge_runtime/task/task_factory.h"
#include "plugin/device/ascend/kernel/ffts/ffts_plus_utils.h"

namespace mindspore::ge::model_runner {
FftsPlusTask::FftsPlusTask(const ModelContext &model_context, const std::shared_ptr<FftsPlusTaskInfo> &task_info)
    : TaskRepeater<FftsPlusTaskInfo>(model_context, task_info), task_info_(task_info) {
  MS_EXCEPTION_IF_NULL(task_info);

  auto stream_list = model_context.stream_list();
  if (stream_list.size() == 1) {
    stream_ = stream_list[0];
  } else if (stream_list.size() > task_info->stream_id()) {
    stream_ = stream_list[task_info->stream_id()];
  } else {
    MS_LOG(EXCEPTION) << "Index: " << task_info->stream_id() << " >= stream_list.size(): " << stream_list.size();
  }
}

FftsPlusTask::~FftsPlusTask() {
  if (task_params_base_ != nullptr) {
    rtError_t rt_ret = rtFree(task_params_base_);
    if (rt_ret != RT_ERROR_NONE) {
      MS_LOG(ERROR) << "Call rt api rtFree failed, ret: " << rt_ret;
    }
    task_params_base_ = nullptr;
  }

  if (rt_ffts_plus_task_.fftsPlusSqe != nullptr) {
    delete rt_ffts_plus_task_.fftsPlusSqe;
    rt_ffts_plus_task_.fftsPlusSqe = nullptr;
  }

  if (rt_ffts_plus_task_.descBuf != nullptr) {
    delete[] reinterpret_cast<const rtFftsPlusComCtx_t *>(rt_ffts_plus_task_.descBuf);
    rt_ffts_plus_task_.descBuf = nullptr;
  }

  rt_ffts_plus_task_.descBufLen = 0;
}

void FftsPlusTask::Distribute() {
  MS_LOG(INFO) << "Distribute FFTS+ task start.";

  size_t total_task_param_count = 0;
  for (auto &ctx : task_info_->ctxs()) {
    total_task_param_count += ctx->task_param_count;
  }

  auto rt_ret = rtMalloc(&task_params_base_, sizeof(void *) * total_task_param_count, RT_MEMORY_HBM);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtMalloc failed, ret: " << rt_ret << " mem size "
                      << sizeof(void *) * total_task_param_count;
  }

  uintptr_t task_params_addr = reinterpret_cast<uintptr_t>(task_params_base_);
  for (auto &ctx : task_info_->ctxs()) {
    if (ctx->type == RT_CTX_TYPE_FLUSH_DATA || ctx->type == RT_CTX_TYPE_INVALIDATE_DATA ||
        ctx->type == RT_CTX_TYPE_WRITEBACK_DATA) {
      MS_LOG(DEBUG) << "ctx: " << ctx->id << " is data ctx.";
      continue;
    }
    // TODO: other ctxs
    UpdateAicAivCtx(ctx, reinterpret_cast<void *>(task_params_addr));

    task_params_addr += sizeof(void *) * ctx->task_param_count;
  }

  rtFftsPlusSqe_t *sqe = new rtFftsPlusSqe_t(task_info_->sqe());
  rtFftsPlusComCtx_t *ctxs = new rtFftsPlusComCtx_t[sqe->totalContextNum];
  for (auto i = 0; i < sqe->totalContextNum; ++i) {
    ctxs[i] = task_info_->ctxs()[i]->rt_comm_ctx;
  }

  rt_ffts_plus_task_.fftsPlusSqe = sqe;
  rt_ffts_plus_task_.descBuf = ctxs;
  rt_ffts_plus_task_.descBufLen = sizeof(rtFftsPlusComCtx_t) * sqe->totalContextNum;
  kernel::DumpFftsPlusTaskInfo(rt_ffts_plus_task_);

  // TODO: debug
  if (std::getenv("FFTS_PLUS_NOT_RUN") != nullptr) {
    MS_LOG(EXCEPTION) << "...Test ffts plus load task...";
  }

  MS_LOG(INFO) << "DistributeTbeTask start.";
  auto dump_flag = task_info_->dump_flag() ? RT_KERNEL_DUMPFLAG : RT_KERNEL_DEFAULT;
  rt_ret = rtFftsPlusTaskLaunchWithFlag(&rt_ffts_plus_task_, stream_, dump_flag);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtFftsPlusTaskLaunchWithFlag failed, ret: " << rt_ret << ", stream: " << stream_
                      << ", dump_flag: " << dump_flag;
  }

  MS_LOG(INFO) << "[DataDump] task name: " << task_info_->op_name() << " dump_flag: " << dump_flag;
}

void FftsPlusTask::UpdateAicAivCtx(const FftsPlusTaskInfo::CtxPtr &ctx_ptr, void *task_params_addr) {
  auto aic_aiv_ctx = std::dynamic_pointer_cast<FftsPlusTaskInfo::AicAivCtx>(ctx_ptr);
  MS_EXCEPTION_IF_NULL(aic_aiv_ctx);

  auto &rt_ctx = aic_aiv_ctx->rt_ctx;
  MS_ASSERT(!aic_aiv_ctx->stub_func.empty());

  // Task start pc
  rtError_t rt_ret = rtGetFunctionByName(const_cast<char *>(aic_aiv_ctx->stub_func.c_str()), &stub_func_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtGetFunctionByName failed, ret: " << rt_ret;
  }
  MS_LOG(INFO) << "TbeTask: stub_func = " << aic_aiv_ctx->stub_func;

  void *dev_func = nullptr;
  rtGetAddrByFun(stub_func_, &dev_func);

  void *start_pc = nullptr;
  uint32_t prefetch_cnt = 0;
  rt_ret = rtGetAddrAndPrefCntWithHandle(dev_func, const_cast<char *>(aic_aiv_ctx->stub_func.c_str()), &start_pc,
                                         &prefetch_cnt);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtGetAddrAndPrefCntWithHandle failed, ret: " << rt_ret;
  }
  MS_LOG(INFO) << "TbeTask: start_pc = " << start_pc;

  rt_ctx.nonTailTaskStartPcL = reinterpret_cast<uintptr_t>(start_pc) & 0xFFFFFFFFU;
  rt_ctx.nonTailTaskStartPcH = (reinterpret_cast<uintptr_t>(start_pc) >> 32) & 0xFFFFU;
  rt_ctx.tailTaskStartPcL = rt_ctx.nonTailTaskStartPcL;
  rt_ctx.tailTaskStartPcH = rt_ctx.nonTailTaskStartPcH;

  // Task parameter addresses
  std::vector<void *> tensor_addrs = aic_aiv_ctx->input_addrs;
  tensor_addrs.insert(tensor_addrs.end(), aic_aiv_ctx->output_addrs.begin(), aic_aiv_ctx->output_addrs.end());
  tensor_addrs.insert(tensor_addrs.end(), aic_aiv_ctx->workspace_addrs.begin(), aic_aiv_ctx->workspace_addrs.end());

  auto params_size = tensor_addrs.size() * sizeof(void *);
  rt_ret = aclrtMemcpy(task_params_addr, params_size, tensor_addrs.data(), params_size, ACL_MEMCPY_HOST_TO_DEVICE);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtMemcpy failed, ret: " << rt_ret;
  }

  rt_ctx.taskParamPtrBaseL = reinterpret_cast<uintptr_t>(task_params_addr) & 0xFFFFFFFFU;
  rt_ctx.taskParamPtrBaseH = (reinterpret_cast<uintptr_t>(task_params_addr) >> 32) & 0xFFFFU;
  rt_ctx.taskParamPtrOffset = 0;
}

REGISTER_TASK(TaskInfoType::FFTS_PLUS, FftsPlusTask, FftsPlusTaskInfo);
}  // namespace mindspore::ge::model_runner
