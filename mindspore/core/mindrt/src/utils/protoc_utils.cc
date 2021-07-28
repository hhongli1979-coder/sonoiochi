/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "utils/protoc_utils.h"
#include <string>
#include "actor/log.h"
#include "securec/include/securec.h"

using namespace std;
namespace mindspore {

void DeletePbcPtr(void *ptr) {
  if (ptr == nullptr) {
    return;
  }
  protobuf_c_message_free_unpacked(reinterpret_cast<ProtobufCMessage *>(ptr), nullptr);
}

namespace utils {

string PackProtocPtrToStringImpl(const ProtobufCMessage *msg) {
  string empty;
  if (msg == nullptr) {
    return empty;
  }
  size_t size = protobuf_c_message_get_packed_size(msg);
  if (size == 0) {
    return "";
  }

  uint8_t *buf = reinterpret_cast<uint8_t *>(malloc(size));
  if (buf == nullptr) {
    return empty;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, size, 0, size);
  protobuf_c_message_pack(msg, buf);
  string str(reinterpret_cast<char *>(buf), size);

  free(buf);
  return std::move(str);
}

ProtobufCMessage *DeepCopyProtocPtrImpl(const ProtobufCMessage *msg, const ProtobufCMessageDescriptor *desc) {
  if (msg == nullptr || desc == nullptr) {
    return nullptr;
  }
  size_t size = protobuf_c_message_get_packed_size((const ProtobufCMessage *)(msg));
  if (size == 0) {
    return nullptr;
  }

  uint8_t *buf = reinterpret_cast<uint8_t *>(malloc(size));
  if (buf == nullptr) {
    return nullptr;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, size, 0, size);
  protobuf_c_message_pack((const ProtobufCMessage *)msg, buf);

  string str(reinterpret_cast<char *>(buf), size);
  free(buf);

  ProtobufCMessage *ptr =
    protobuf_c_message_unpack(desc, nullptr, str.size(), reinterpret_cast<const uint8_t *>(str.data()));

  if (ptr == nullptr) {
    return nullptr;
  }

  return ptr;
}

char *DeepCopyChar(const char *str) {
  if (str == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Parameter failed");
    return nullptr;
  }

  char *buf = reinterpret_cast<char *>(malloc(strlen(str) + 1));
  if (buf == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Malloc failed");
    return nullptr;
  }
  size_t len = strlen(str) + 1;
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, len, 0, len);
  errno_t rc = memcpy_s(buf, len, str, strlen(str));
  if (rc != EOK) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Memcpy failed");
    free(buf);
    return nullptr;
  } else {
    buf[strlen(str)] = 0;
    return buf;
  }
}

char *StringToProtocBuffer(const string &str) {
  if (str.empty()) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Parameter failed");
    return nullptr;
  }

  char *buf = reinterpret_cast<char *>(malloc(str.size() + 1));
  if (nullptr == buf) {
    //   ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Malloc failed");
    return nullptr;
  }

  size_t len = str.size() + 1;
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, len, 0, len);
  errno_t rc = memcpy_s(buf, len, str.data(), str.size());

  if (rc != EOK) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Memcpy failed");
    free(buf);
    return nullptr;
  } else {
    buf[str.size()] = 0;
    return buf;
  }
}

bool CopyToBytes(const void *src, size_t len, ProtobufCBinaryData *destBytes) {
  if (len == 0) {
    return false;
  }
  uint8_t *buf = reinterpret_cast<uint8_t *>(malloc(len));
  if (buf == nullptr) {
    return false;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, len, 0, len);
  errno_t rc = memcpy_s(buf, len, src, len);
  if (rc != EOK) {
    free(buf);
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Copy Bytes failed");
    return false;
  }

  destBytes->len = len;
  destBytes->data = buf;
  return true;
}

bool DeepCopyBytes(const ProtobufCBinaryData &srcBytes, ProtobufCBinaryData *destBytes) {
  return CopyToBytes(srcBytes.data, srcBytes.len, destBytes);
}

bool DeepCopyCharsToBytes(const char *srcChar, ProtobufCBinaryData *destBytes) {
  if (srcChar == nullptr) {
    return false;
  }
  return CopyToBytes(srcChar, strlen(srcChar) + 1, destBytes);
}

}  // namespace utils
}  // namespace mindspore
