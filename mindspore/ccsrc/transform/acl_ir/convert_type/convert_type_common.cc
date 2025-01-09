/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "transform/acl_ir/convert_type/convert_type_common.h"
#include <string>
#include "utils/log_adapter.h"

namespace mindspore::transform {
void ConvertTypesUtils::PrintLog(std::string log, ConvertLog level) {
  switch (level) {
    case ConvertLog::DEBUG:
      MS_LOG(DEBUG) << log;
      break;
    case ConvertLog::INFO:
      MS_LOG(INFO) << log;
      break;
    case ConvertLog::WARNING:
      MS_LOG(WARNING) << log;
      break;
    case ConvertLog::ERROR:
      MS_LOG(ERROR) << log;
      break;
    case ConvertLog::EXCEPTION:
      MS_LOG(EXCEPTION) << log;
    default:
      break;
  }
}
}  // namespace mindspore::transform
