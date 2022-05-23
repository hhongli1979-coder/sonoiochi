/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/ffts/ffts_plus_utils.h"

#include <memory>
#include <string>
#include <vector>
#include <map>
#include <utility>
#include <algorithm>
#include "runtime/rt.h"
#include "utils/ms_context.h"
#include "plugin/device/ascend/hal/device/ge_runtime/task_info.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace kernel {
using FftsPlusTaskInfo = ge::model_runner::FftsPlusTaskInfo;

namespace {

std::string GetCtxTypeStr(uint16_t type) {
  const std::map<uint16_t, std::string> type_map = {{RT_CTX_TYPE_AICORE, "RT_CTX_TYPE_AICORE"},
                                                    {RT_CTX_TYPE_AIV, "RT_CTX_TYPE_AIV"},
                                                    {RT_CTX_TYPE_NOTIFY_WAIT, "RT_CTX_TYPE_NOTIFY_WAIT"},
                                                    {RT_CTX_TYPE_NOTIFY_RECORD, "RT_CTX_TYPE_NOTIFY_RECORD"},
                                                    {RT_CTX_TYPE_WRITE_VALUE, "RT_CTX_TYPE_WRITE_VALUE"},
                                                    {RT_CTX_TYPE_MIX_AIC, "RT_CTX_TYPE_MIX_AIC"},
                                                    {RT_CTX_TYPE_MIX_AIV, "RT_CTX_TYPE_MIX_AIV"},
                                                    {RT_CTX_TYPE_SDMA, "RT_CTX_TYPE_SDMA"},
                                                    {RT_CTX_TYPE_FLUSH_DATA, "RT_CTX_TYPE_FLUSH_DATA"},
                                                    {RT_CTX_TYPE_INVALIDATE_DATA, "RT_CTX_TYPE_INVALIDATE_DATA"},
                                                    {RT_CTX_TYPE_WRITEBACK_DATA, "RT_CTX_TYPE_WRITEBACK_DATA"},
                                                    {RT_CTX_TYPE_AICPU, "RT_CTX_TYPE_AICPU"},
                                                    {RT_CTX_TYPE_COND_SWITCH, "RT_CTX_TYPE_COND_SWITCH"},
                                                    {RT_CTX_TYPE_CASE_SWITCH, "RT_CTX_TYPE_CASE_SWITCH"},
                                                    {RT_CTX_TYPE_AT_START, "RT_CTX_TYPE_AT_START"},
                                                    {RT_CTX_TYPE_AT_END, "RT_CTX_TYPE_AT_END"},
                                                    {RT_CTX_TYPE_LABEL, "RT_CTX_TYPE_LABEL"},
                                                    {RT_CTX_TYPE_PERSISTENT_CACHE, "RT_CTX_TYPE_PERSISTENT_CACHE"}};

  auto iter = type_map.find(type);
  if (iter != type_map.end()) {
    return iter->second;
  }

  return "";
}

void Print(const string &str) { MS_LOG(INFO) << str; }

template <class T>
void PrintNums(const string &prefix, T *nums, size_t count) {
  string str = "  " + prefix;
  for (size_t i = 0; i < count; ++i) {
    str += " " + std::to_string(nums[i]);
  }
  Print(str);
}

void PrintNum(const string &prefix, uint64_t num) { Print("  " + prefix + " " + std::to_string(num)); }

void PrintNonZeroNum(const string &prefix, uint64_t num) {
  if (num != 0) {
    PrintNum(prefix, num);
  }
}

void PrintString(const string &prefix, const string &str) { Print("  " + prefix + " " + str); }

void PrintPointers(const string &prefix, const std::vector<void *> &ptrs) {
  string str = "  " + prefix;
  for (auto ptr : ptrs) {
    str += " " + std::to_string(reinterpret_cast<uintptr_t>(ptr));
  }
  Print(str);
}

void DumpFftsPlusSqe(const rtFftsPlusSqe_t &sqe) {
  Print("ffts plus sqe {");
  PrintNum("sqeHeader.blockDim:", sqe.sqeHeader.blockDim);
  PrintNum("totalContextNum:", sqe.totalContextNum);
  PrintNum("readyContextNum:", sqe.readyContextNum);
  PrintNum("preloadContextNum:", sqe.preloadContextNum);
  PrintNum("fftsType:", sqe.fftsType);
  Print("}");
}

void DumpFftsPlusCtx(const rtFftsPlusAicAivCtx_t &rt_ctx) {
  PrintNum("successorNum:", rt_ctx.successorNum);
  PrintNums("successorList:", rt_ctx.successorList, rt_ctx.successorNum);

  PrintNum("aten:", rt_ctx.aten);
  PrintNonZeroNum("prefetchConfig:", rt_ctx.prefetchConfig);
  PrintNum("predCnt:", rt_ctx.predCnt);
  PrintNonZeroNum("schem:", rt_ctx.schem);
  PrintNonZeroNum("icachePrefetchCnt:", rt_ctx.icachePrefetchCnt);
  PrintNum("atm:", rt_ctx.atm);
  PrintNonZeroNum("prefetchEnableBitmap:", rt_ctx.prefetchEnableBitmap);
  PrintNonZeroNum("prefetchOnceBitmap:", rt_ctx.prefetchOnceBitmap);

  PrintNonZeroNum("pmg:", rt_ctx.pmg);
  PrintNonZeroNum("ns:", rt_ctx.ns);
  PrintNonZeroNum("partId:", rt_ctx.partId);
  PrintNonZeroNum("qos:", rt_ctx.qos);

  PrintNum("threadId:", rt_ctx.threadId);
  PrintNum("threadDim:", rt_ctx.threadDim);

  PrintNum("nonTailBlockdim:", rt_ctx.nonTailBlockdim);
  PrintNum("tailBlockdim:", rt_ctx.tailBlockdim);

  PrintNonZeroNum("taskParamPtrBaseL:", rt_ctx.taskParamPtrBaseL);
  PrintNonZeroNum("taskParamPtrBaseH:", rt_ctx.taskParamPtrBaseH);
  PrintNonZeroNum("taskParamPtrOffset:", rt_ctx.taskParamPtrOffset);

  PrintNonZeroNum("nonTailTaskStartPcL:", rt_ctx.nonTailTaskStartPcL);
  PrintNonZeroNum("nonTailTaskStartPcH:", rt_ctx.nonTailTaskStartPcH);
  PrintNonZeroNum("tailTaskStartPcL:", rt_ctx.tailTaskStartPcL);
  PrintNonZeroNum("tailTaskStartPcH:", rt_ctx.tailTaskStartPcH);

  PrintNums("srcSlot:", rt_ctx.srcSlot, sizeof(rt_ctx.srcSlot) / sizeof(uint16_t));
}

void DumpFftsPlusCtx(const rtFftsPlusDataCtx_t &rt_ctx) {
  PrintNum("successorNum:", rt_ctx.successorNum);
  PrintNums("successorList:", rt_ctx.successorList, rt_ctx.successorNum);

  PrintNum("aten:", rt_ctx.aten);
  PrintNonZeroNum("cnt:", rt_ctx.cnt);

  PrintNum("atm:", rt_ctx.atm);
  PrintNonZeroNum("pmg:", rt_ctx.pmg);
  PrintNonZeroNum("ns:", rt_ctx.ns);
  PrintNonZeroNum("partId:", rt_ctx.partId);
  PrintNonZeroNum("qos:", rt_ctx.qos);

  PrintNum("threadId:", rt_ctx.threadId);
  PrintNum("threadDim:", rt_ctx.threadDim);

  PrintNum("origConsumerCounter:", rt_ctx.origConsumerCounter);
  PrintNum("runConsumerCounter:", rt_ctx.runConsumerCounter);

  PrintNum("addressBaseL:", rt_ctx.addressBaseL);
  PrintNum("addressBaseH:", rt_ctx.addressBaseH);
  PrintNum("addressOffset:", rt_ctx.addressOffset);

  PrintNum("nonTailNumOutter:", rt_ctx.nonTailNumOutter);
  PrintNum("nonTailNumInner:", rt_ctx.nonTailNumInner);
  PrintNum("nonTailLengthInner:", rt_ctx.nonTailLengthInner);
  PrintNum("nonTailStrideOutter:", rt_ctx.nonTailStrideOutter);
  PrintNum("nonTailStrideInner:", rt_ctx.nonTailStrideInner);

  PrintNum("tailNumOutter:", rt_ctx.tailNumOutter);
  PrintNum("tailNumInner:", rt_ctx.tailNumInner);
  PrintNum("tailLengthInner:", rt_ctx.tailLengthInner);
  PrintNum("tailStrideOutter:", rt_ctx.tailStrideOutter);
  PrintNum("tailStrideInner:", rt_ctx.tailStrideInner);
}

void DumpFftsPlusCtx(const rtFftsPlusComCtx_t &rt_ctx, uint32_t ctx_id) {
  PrintString("contextType:", std::to_string(rt_ctx.contextType) + " (" + GetCtxTypeStr(rt_ctx.contextType) + ")");

  switch (rt_ctx.contextType) {
    case RT_CTX_TYPE_AICORE:
    case RT_CTX_TYPE_AIV: {
      DumpFftsPlusCtx(*reinterpret_cast<const rtFftsPlusAicAivCtx_t *>(&rt_ctx));
      break;
    }
    case RT_CTX_TYPE_FLUSH_DATA:
    case RT_CTX_TYPE_INVALIDATE_DATA:
    case RT_CTX_TYPE_WRITEBACK_DATA: {
      DumpFftsPlusCtx(*reinterpret_cast<const rtFftsPlusDataCtx_t *>(&rt_ctx));
      break;
    }
    default: {
      MS_LOG(EXCEPTION) << " Unknown context type: " << rt_ctx.contextType << ", ctx_id: " << ctx_id << ".";
      break;
    }
  }
}

void DumpFftsPlusCtx(const FftsPlusTaskInfo::AicAivCtx &ctx) {
  PrintString("stub_func:", ctx.stub_func);
  PrintNum("task_param_count:", ctx.task_param_count);
  PrintPointers("input_addrs:", ctx.input_addrs);
  PrintPointers("output_addrs:", ctx.output_addrs);
  PrintPointers("workspace_addrs:", ctx.workspace_addrs);
  DumpFftsPlusCtx(ctx.rt_comm_ctx, ctx.id);
}

void DumpFftsPlusCtx(const FftsPlusTaskInfo::DataCtx &ctx) { DumpFftsPlusCtx(ctx.rt_comm_ctx, ctx.id); }
}  // namespace

void DumpFftsPlusTaskInfo(const rtFftsPlusTaskInfo_t &task) {
  MS_EXCEPTION_IF_NULL(task.fftsPlusSqe);
  DumpFftsPlusSqe(*task.fftsPlusSqe);
  MS_ASSERT(task.descBufLen == sizeof(rtFftsPlusComCtx_t) * task.fftsPlusSqe->totalContextNum);

  MS_EXCEPTION_IF_NULL(task.descBuf);
  auto *ctxs = reinterpret_cast<const rtFftsPlusComCtx_t *>(task.descBuf);
  for (auto i = 0; i < task.fftsPlusSqe->totalContextNum; ++i) {
    Print("ffts plus context " + std::to_string(i) + " {");
    DumpFftsPlusCtx(ctxs[i], i);
    Print("}");
  }
}

void DumpFftsPlusTaskInfo(const FftsPlusTaskInfo &task_info) {
  DumpFftsPlusSqe(task_info.sqe());

  for (auto &ctx : task_info.ctxs()) {
    Print("ffts plus context " + std::to_string(ctx->id) + " {");
    switch (ctx->type) {
      case RT_CTX_TYPE_AICORE:
      case RT_CTX_TYPE_AIV: {
        DumpFftsPlusCtx(*std::dynamic_pointer_cast<FftsPlusTaskInfo::AicAivCtx>(ctx));
        break;
      }
      case RT_CTX_TYPE_FLUSH_DATA:
      case RT_CTX_TYPE_INVALIDATE_DATA:
      case RT_CTX_TYPE_WRITEBACK_DATA: {
        DumpFftsPlusCtx(*std::dynamic_pointer_cast<FftsPlusTaskInfo::DataCtx>(ctx));
        break;
      }
      default: {
        MS_LOG(EXCEPTION) << " Unknown context type: " << ctx->type << ", ctx_id: " << ctx->id << ".";
        break;
      }
    }
    Print("}");
  }
}

}  // namespace kernel
}  // namespace mindspore
