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

#include "include/common/callback.h"
#include "tools/debug_func.h"
#include "tools/silent_detect/checksum/checksum_mgr.h"
#include "tools/silent_detect/silent_detect_config_parser.h"
#include "tools/tensor_dump/tensordump_utils.h"

#include "tools/summary/summary.h"
#include "tools/data_dump/dump_json_parser.h"
#include "tools/data_dump/e2e_dump.h"

namespace mindspore {
namespace tools {

using checksum::NeedEnableCheckSum;
using datadump::MbufTensorDumpCallback;
using silentdetect::IsSilentDetectEnable;
using mindspore::tools::summary::RecurseSetSummaryNodesForAllGraphs;
using mindspore::tools::summary::RegisterSummaryCallBackFunc;
using mindspore::tools::summary::SummaryTensor;
using mindspore::InputNeedDump;
using mindspore::async_dump_enabled;
using mindspore::e2e_dump_enabled;
using mindspore::path;
using mindspore::GenerateDumpPath;

REGISTER_COMMON_CALLBACK(DebugOnStepBegin);
REGISTER_COMMON_CALLBACK(DebugPostLaunch);
REGISTER_COMMON_CALLBACK(DebugOnStepEnd);
REGISTER_COMMON_CALLBACK(DebugFinalize);
REGISTER_COMMON_CALLBACK(MbufTensorDumpCallback);
REGISTER_COMMON_CALLBACK(NeedEnableCheckSum);
REGISTER_COMMON_CALLBACK(IsSilentDetectEnable);
REGISTER_COMMON_CALLBACK(RegisterSummaryCallBackFunc);
REGISTER_COMMON_CALLBACK(RecurseSetSummaryNodesForAllGraphs);
REGISTER_COMMON_CALLBACK(SummaryTensor);
REGISTER_COMMON_CALLBACK(InputNeedDump);
REGISTER_COMMON_CALLBACK(async_dump_enabled);
REGISTER_COMMON_CALLBACK(e2e_dump_enabled);
REGISTER_COMMON_CALLBACK(path);
REGISTER_COMMON_CALLBACK(GenerateDumpPath);
}  // namespace tools
}  // namespace mindspore
