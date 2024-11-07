/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/profiler/mstx_mgr.h"
#include "transform/symbol/mstx_symbol.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore {
namespace profiler {
namespace ascend {

static std::unordered_map<int, mstxRangeId> g_rangeIdMap;
static std::mutex g_rangeIdMapMtx;

void MstxMgr::Mark(const char* message, const aclrtStream stream)
{
    MS_LOG(INFO) << "Start to mstx mark";
    if (!isMstxEnable()) {
        return;
    }
    if (stream == nullptr) {
        CALL_MSTX_API(mstxMarkA, message, stream);
        return;
    } else {
        return; // todo : launch tx task on stream
    }
}

int MstxMgr::RangeStart(const char* message, const aclrtStream stream)
{
    MS_LOG(INFO) << "Start to mstx range start";
    if (!isMstxEnable()) {
        return 0;
    }
    int msRangeId = msRangeId_++;
    if (stream == nullptr) {
        auto id = CALL_MSTX_API(mstxRangeStartA, message, stream);
        std::lock_guard<std::mutex> lock(g_rangeIdMapMtx);
        g_rangeIdMap.insert(std::make_pair(msRangeId, id));
        return msRangeId;
    }
    {
        std::lock_guard<std::mutex> lock(mtx_);
        ptRangeIdsWithStream_.insert(msRangeId);
    }
    return msRangeId; // todo : launch tx task on stream
}

void MstxMgr::RangeEnd(int msRangeId)
{
    MS_LOG(INFO) << "Start to mstx range end, id: " << msRangeId;
    if (msRangeId == 0 || !isMstxEnable()) {
        return;
    }
    mstxRangeId id = 0;
    {
        std::lock_guard<std::mutex> lock(g_rangeIdMapMtx);
        auto iter = g_rangeIdMap.find(msRangeId);
        if (iter == g_rangeIdMap.end()) {
            return;
        }
        id = iter->second;
        g_rangeIdMap.erase(iter);
    }
    bool rangeIdWithStream = false;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto iter = ptRangeIdsWithStream_.find(msRangeId);
        if (iter != ptRangeIdsWithStream_.end()) {
            rangeIdWithStream = true;
            ptRangeIdsWithStream_.erase(iter);
        }
    }
    if (!rangeIdWithStream) {
        CALL_MSTX_API(mstxRangeEnd, id);
    }
    return; // todo : launch tx task on stream
}
} // namespace ascend
} // namespace profiler
} // namespace mindspore