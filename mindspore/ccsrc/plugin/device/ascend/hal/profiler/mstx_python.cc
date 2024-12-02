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
 
#include <string>
#include <pybind11/pybind11.h>
#include "acl/acl_prof.h"
#include "plugin/device/ascend/hal/profiler/mstx_mgr.h"
#include "utils/log_adapter.h"
#include "pybind_api/hal/stream_py.h"

namespace mindspore {
namespace profiler {
namespace ascend {

namespace py = pybind11;

void MstxMarkWrapper(const std::string &message, 
                    const std::shared_ptr<mindspore::hal::StreamPy> &stream = nullptr) {
    aclrtStream stream_handle = nullptr;
    if (stream != nullptr) {
        stream_handle = static_cast<aclrtStream>(stream->stream());
    }
    MstxMgr::GetInstance().Mark(message.c_str(), stream_handle);
}

int MstxRangeStartWrapper(const std::string &message,
                         const std::shared_ptr<mindspore::hal::StreamPy> &stream = nullptr) {
    aclrtStream stream_handle = nullptr;
    if (stream != nullptr) {
        stream_handle = static_cast<aclrtStream>(stream->stream());
    }
    return MstxMgr::GetInstance().RangeStart(message.c_str(), stream_handle);
}

void MstxRangeEndWrapper(int range_id) {
    MstxMgr::GetInstance().RangeEnd(range_id);
}

}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
