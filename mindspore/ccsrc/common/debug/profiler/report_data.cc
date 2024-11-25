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
#include "common/debug/profiler/report_data.h"

namespace mindspore {
namespace profiler {

std::vector<uint8_t> OpRangeData::encode() {
  std::vector<uint8_t> tlvBytes;
  size_t totalSize = tlvBufferLength + op_name.size();
  tlvBytes.reserve(totalSize);

  // Type
  uint16_t dataType = static_cast<uint16_t>(tag);
  encodeFixedData<uint16_t>(dataType, tlvBytes);

  // Length
  encodeFixedData<uint32_t>(totalSize, tlvBytes);

  // Fixed data
  // 5 * 8 = 40 bytes
  encodeFixedData<uint64_t>(thread_id, tlvBytes);
  encodeFixedData<uint64_t>(flow_id, tlvBytes);
  encodeFixedData<uint64_t>(step, tlvBytes);
  encodeFixedData<uint64_t>(start_time_ns, tlvBytes);
  encodeFixedData<uint64_t>(end_time_ns, tlvBytes);
  // 4 bytes
  encodeFixedData<int32_t>(process_id, tlvBytes);
  // 2 * 2 = 4 bytes
  encodeFixedData<uint16_t>(module_index, tlvBytes);
  encodeFixedData<uint16_t>(event_index, tlvBytes);
  encodeFixedData<uint16_t>(stage_index, tlvBytes);
  // 1 byte
  encodeFixedData<int8_t>(level, tlvBytes);
  // 1 * 3 = 3 bytes
  encodeFixedData<bool>(is_async, tlvBytes);
  encodeFixedData<bool>(is_graph_data, tlvBytes);
  encodeFixedData<bool>(is_stage, tlvBytes);

  encodeStrData(static_cast<uint16_t>(OpRangeDataType::NAME), op_name, tlvBytes);
  return tlvBytes;
}
}  // namespace profiler
}  // namespace mindspore
