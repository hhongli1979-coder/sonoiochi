/**
 * Copyright 2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_request.h"

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__ANDROID__) && !defined(ANDROID) && !defined(__APPLE__)
#include <sys/types.h>
#endif
#include <cstdlib>
#include <thread>
#include "minddata/dataset/engine/cache/cache_fbb.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_client.h"
#include "minddata/dataset/include/dataset/constants.h"

namespace mindspore {
namespace dataset {
// This function is called by the client side upon receiving a reply from the server.
// It is used to translate the received protobuf into a TensorRow object.
Status MultiDeviceQueueFetchRowRequest::RestoreRow(TensorRow *out, const void *baseAddr, int64_t *out_addr) {
  RETURN_UNEXPECTED_IF_NULL(out);
  const char *ptr = nullptr;
  int64_t sz = 0;
  // Tap into the reply flag to see where we can find the data. Server may decide the amount is
  // so small that it doesn't use shared memory method.
  auto flag = reply_.flag();
  bool dataOnSharedMemory = BitTest(flag, kMDQDataIsInSharedMemory);
  if (dataOnSharedMemory) {
    CHECK_FAIL_RETURN_UNEXPECTED(baseAddr != nullptr, "Fail to connect to shared memory!");
    auto addr = strtoll(reply_.result().data(), nullptr, kDecimal);
    ptr = reinterpret_cast<const char *>(reinterpret_cast<int64_t>(baseAddr) + addr);
    *out_addr = addr;
    MS_LOG(DEBUG) << "Restore row from shared memory\n";
  } else {
    ptr = reply_.result().data();
    *out_addr = -1;
    MS_LOG(DEBUG) << "Restore row from memory\n";
  }

  auto *offset_array = reinterpret_cast<const int64_t *>(ptr);
  // We asked for one row and the reply always contains one row only
  int64_t num_elements = 1;
  sz = offset_array[num_elements];

  CHECK_FAIL_RETURN_UNEXPECTED(dataOnSharedMemory || sz == reply_.result().length(), "Length mismatch");
  ReadableSlice all(ptr, sz);
  auto len = offset_array[1] - offset_array[0];
  TensorRow row;
  if (len > 0) {
    ReadableSlice row_data(all, offset_array[0], len);
    // Next we de-serialize flat buffer to get back each column
    auto msg = GetTensorRowHeaderMsg(row_data.GetPointer());
    row.setId(msg->row_id());
    auto msg_sz = msg->size_of_this();
    auto row_sz = msg->column()->size();
    auto row_flag = static_cast<TensorRow::TensorRowFlags>(msg->flag());
    row.setFlags(row_flag);
    // Start of the tensor data
    auto ts_offset = msg_sz;
    row.reserve(row_sz);
    for (auto k = 0; k < row_sz; ++k) {
      auto col_ts = msg->column()->Get(k);
      std::shared_ptr<Tensor> ts;
      ReadableSlice data(row_data, ts_offset, msg->data_sz()->Get(k));
      RETURN_IF_NOT_OK(mindspore::dataset::RestoreOneTensor(col_ts, data, &ts));
      row.push_back(ts);
      ts_offset += data.GetSize();
    }
  } else {
    CHECK_FAIL_RETURN_UNEXPECTED(len == 0, "Data corruption detected.");
  }
  *out = std::move(row);
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
