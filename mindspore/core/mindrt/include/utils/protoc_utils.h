/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: proto c utility functions
 * Author: w00307748
 * Create: 2019-2-14
 */

#ifndef LATEBUS_PROTOC_UTILS_H
#define LATEBUS_PROTOC_UTILS_H
#include "protobuf-c/protobuf-c.h"
#include "securec/include/securec.h"
#include <list>
#include <memory>
#include <string>
#include <vector>
#include "actor/log.h"

namespace mindspore {

void DeletePbcPtr(void *ptr);

template <typename T>
T *MallocPtr() {
  size_t msgSize = sizeof(T);
  if (msgSize == 0) {
    return nullptr;
  }

  T *baseMsg = (T *)malloc(msgSize);

  if (baseMsg == nullptr) {
    return nullptr;
  }

  errno_t rc = memset_s(baseMsg, msgSize, 0, msgSize);
  if (rc != EOK) {
    free(baseMsg);
    return nullptr;
  }

  return baseMsg;
}

template <typename T>
T **MallocSecondLevelPtr(const size_t &size) {
  size_t msgPtrSize = sizeof(T *);
  if (size == 0 || msgPtrSize == 0) {
    return nullptr;
  }

  // Determine whether size and msgPtrSize can be multiplied with overflow
  size_t multiSize = msgPtrSize * size;
  if (multiSize / size != msgPtrSize) {
    return nullptr;
  }

  T **ptr = (T **)malloc(multiSize);
  if (ptr == nullptr) {
    return nullptr;
  }

  for (uint64_t i = 0; i < size; i++) {
    ptr[i] = nullptr;
  }
  return ptr;
}

template <typename T>
T *MakeProtocPtr(void method(T *msg)) {
  T *baseMsg = MallocPtr<T>();
  if (baseMsg == nullptr) {
    return nullptr;
  }
  method(baseMsg);
  return baseMsg;
}

template <typename T>
std::unique_ptr<T, decltype(&DeletePbcPtr)> MakeUniqueProtoc(void method(T *msg)) {
  std::unique_ptr<T, decltype(&DeletePbcPtr)> msg(MallocPtr<T>(), &DeletePbcPtr);
  if (msg == nullptr) {
    return msg;
  }
  method(msg.get());
  return msg;
}

template <typename T>
std::shared_ptr<T> MakeSharedProtoc(void method(T *msg)) {
  std::shared_ptr<T> msg(MallocPtr<T>(), &DeletePbcPtr);
  if (msg == nullptr) {
    return msg;
  }
  method(msg.get());
  return msg;
}

template <typename T>
T **MakeRepeatedProtoc(size_t size, void method(T *msg)) {
  T **ptr = MallocSecondLevelPtr<T>(size);
  if (ptr == nullptr) {
    return nullptr;
  }

  bool err = false;

  for (uint64_t i = 0; i < size; i++) {
    T *data = MallocPtr<T>();
    if (data == nullptr) {
      err = true;
      break;
    }
    method(data);
    ptr[i] = data;
  }

  if (err) {
    for (uint64_t i = 0; i < size; i++) {
      if (ptr[i] != nullptr) {
        protobuf_c_message_free_unpacked((ProtobufCMessage *)ptr[i], nullptr);
      }
    }
    free(ptr);
    return nullptr;
  }
  return ptr;
}

namespace utils {

template <typename T>
void FreeUnpackedProtocPtr(T *&msg) {
  if (msg == nullptr) {
    return;
  }
  protobuf_c_message_free_unpacked((ProtobufCMessage *)msg, nullptr);
}

#define SafeFree(ptr)     \
  {                       \
    if (ptr != nullptr) { \
      free(ptr);          \
    }                     \
    ptr = nullptr;        \
  }

#define SafeDelete(ptr)   \
  {                       \
    if (ptr != nullptr) { \
      delete ptr;         \
    }                     \
    ptr = nullptr;        \
  }

#define SafeDeleteProtoc(ptr)                       \
  {                                                 \
    if (ptr != nullptr) {                           \
      mindspore::utils::FreeUnpackedProtocPtr(ptr); \
    }                                               \
    ptr = nullptr;                                  \
  }

#define CheckedNullExit(ptr)                                                                            \
  {                                                                                                     \
    if (ptr == nullptr) {                                                                               \
      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "ptr null,will exit"); \
      BUS_EXIT("Exit for Bad alloction or Dynamic cast failed.");                                       \
    }                                                                                                   \
  }

#define CheckedNullReturn(ptr) \
  {                            \
    if (ptr == nullptr) {      \
      return;                  \
    }                          \
  }

#define CheckedNullReturnValue(ptr, ret) \
  {                                      \
    if (ptr == nullptr) {                \
      return ret;                        \
    }                                    \
  }

// use with do{}while(0) so that can be used as catch. for example, new an object named
// a, and then new a lot objects b/c/d and need add them to a, but if b/c/d is nullptr,
// the object a is invalid, need be deleted and return nullptr.
// See ResourceHolder::ChangeAgentToCadInfo
#define CheckedNullBreak(ptr) \
  {                           \
    if (ptr == nullptr) {     \
      break;                  \
    }                         \
  }

template <typename T>
class AutoDelete {
 public:
  AutoDelete(T *&_t) : t(_t){};
  virtual ~AutoDelete() { SafeDelete(t); }

 private:
  T *&t;
};

template <typename T>
class AutoDeleteProtoc {
 public:
  AutoDeleteProtoc(T *&_t) : t(_t){};
  virtual ~AutoDeleteProtoc() { SafeDeleteProtoc(t); }

 private:
  T *&t;
};

template <typename T>
class AutoDeleteVector {
 public:
  AutoDeleteVector(std::vector<T *> &_tv) : tv(_tv){};
  virtual ~AutoDeleteVector() {
    for (auto it = tv.begin(); it != tv.end(); it++) {
      SafeDelete(*it);
    }
    tv.clear();
  }

 private:
  std::vector<T *> &tv;
};

template <typename T>
class AutoDeleteList {
 public:
  AutoDeleteList(std::list<T *> &_tl) : tl(_tl){};
  virtual ~AutoDeleteList() {
    for (auto it = tl.begin(); it != tl.end(); it++) {
      SafeDelete(*it);
    }
    tl.clear();
  }

 private:
  std::list<T *> &tl;
};

std::string PackProtocPtrToStringImpl(const ProtobufCMessage *msg);
char *StringToProtocBuffer(const std::string str);

template <typename T>
std::string PackProtocPtrToString(const T *msg) {
  if (msg == nullptr) {
    return std::string();
  }
  return PackProtocPtrToStringImpl((const ProtobufCMessage *)(msg));
}

template <typename T>
T *UnpackStringToProtocPtr(const std::string &str, const ProtobufCMessageDescriptor *desc) {
  if (str.empty() || desc == nullptr) {
    return nullptr;
  }
  return (T *)protobuf_c_message_unpack(desc, nullptr, str.size(),
                                        reinterpret_cast<uint8_t *>(const_cast<char *>(str.data())));
}

char *DeepCopyChar(const char *str);

ProtobufCMessage *DeepCopyProtocPtrImpl(const ProtobufCMessage *msg, const ProtobufCMessageDescriptor *desc);

// Deep copy a protoc binary data(bytes) to a new protoc binary data(bytes).
bool DeepCopyBytes(const ProtobufCBinaryData &srcBytes, ProtobufCBinaryData *destBytes);

// Deep copy a char * to a new protoc binary data(bytes).
bool DeepCopyCharsToBytes(const char *charPtr, ProtobufCBinaryData *destBytes);

template <typename T>
T *DeepCopyProtocPtr(const T *msg) {
  if (msg == nullptr) {
    return nullptr;
  }

  T *copyPtr = (T *)DeepCopyProtocPtrImpl((const ProtobufCMessage *)(msg), msg->base.descriptor);
  return copyPtr;
}

template <typename T>
T **CreateRepeatedProtoc(size_t size, const ProtobufCMessageDescriptor *desc) {
  if (desc == nullptr) {
    return nullptr;
  }

  T **ptr = MallocSecondLevelPtr<T>(size);
  if (ptr == nullptr) {
    return nullptr;
  }

  bool err = false;

  for (size_t i = 0; i < size; i++) {
    T *data = MallocPtr<T>();
    if (data == nullptr) {
      err = true;
      break;
    }
    protobuf_c_message_init(desc, data);

    ptr[i] = data;
  }

  if (err) {
    for (size_t i = 0; i < size; i++) {
      if (ptr[i] != nullptr) {
        SafeDeleteProtoc(ptr[i]);
      }
    }
    free(ptr);
    return nullptr;
  }

  return ptr;
}
/**
 * @brief delete all submsgs to a repeated protoc
 *
 * @param msg, the obj ProtoCMsg**. will be nullptr if delete success..
 * @param size, the size of msg, will be zero if delete success.
 */
template <typename T>
void DeleteRepeatedProtoc(T **&msg, size_t &size) {
  if (msg != nullptr && size != 0) {
    for (size_t i = 0; i < size; i++) {
      if (msg[i] != nullptr) {
        SafeDeleteProtoc(msg[i]);
      }
    }
    free(msg);
    msg = nullptr;
    size = 0;
  }
}

/**
 * @brief Add submsg to a repeated protoc
 *
 * @param msg, the obj ProtoCMsg**. will be changed if add success. can input
 * nullptr.
 * @param oldsize, the old size of msg, will +1 if add success. if msg is
 * nullptr, this must be zero.
 * @param submsg, the added submsg, will be delete and set to nullptr if add
 * failed.
 */
template <typename T>
void AddToRepeatedProtoc(T **&msg, size_t &oldsize, T *&submsg) {
  bool checkParam = (submsg == nullptr) || (msg == nullptr && oldsize != 0) || (msg != nullptr && oldsize == 0);
  if (checkParam) {
    SafeDeleteProtoc(submsg);
    return;
  }

  T **tmp = MallocSecondLevelPtr<T>(oldsize + 1);
  if (tmp == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "malloc memory failed");
    SafeDeleteProtoc(submsg);
    return;
  }
  if (oldsize != 0 && msg != nullptr) {
    auto ret = memcpy_s(tmp, sizeof(T *) * (oldsize + 1), msg, sizeof(T *) * (oldsize));
    if (ret != 0) {
      free(tmp);
      SafeDeleteProtoc(submsg);
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "memcpy_s memory failed");
      return;
    }
  }

  oldsize++;
  if (msg != nullptr) {
    free(msg);
    msg = nullptr;
  }
  msg = tmp;
  msg[oldsize - 1] = submsg;
}

template <typename T>
void DelOneFromRepeatedProtoc(T **&msg, size_t &size, const size_t &index) {
  bool checkParam = ((index >= size) || (msg == nullptr) || (size == 0));
  if (checkParam) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Check param failed.");
    return;
  }
  if (size == 1) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "Repeated protoc will be empty after delete one.");
    FreeUnpackedProtocPtr(msg[0]);
    free(msg);
    size = 0;
    msg = nullptr;
    return;
  }

  T **tmp = MallocSecondLevelPtr<T>(size - 1);
  if (tmp == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "malloc memory failed");
    return;
  }

  size_t j = 0;
  for (size_t i = 0; i < size; i++) {
    if (i == index) {
      FreeUnpackedProtocPtr(msg[i]);
      msg[i] = nullptr;
      continue;
    } else {
      tmp[j++] = msg[i];
    }
  }
  free(msg);
  msg = tmp;
  size -= 1;
}

template <typename T>
T **DeepCopyRepeatedProtoc(T const *const *msg, size_t size) {
  if (msg == nullptr || size == 0) {
    return nullptr;
  }

  T **ptr = MallocSecondLevelPtr<T>(size);
  if (ptr == nullptr) {
    return nullptr;
  }

  bool err = false;

  for (size_t i = 0; i < size; i++) {
    T *data = DeepCopyProtocPtr(msg[i]);
    if (data == nullptr) {
      err = true;
      break;
    }
    ptr[i] = data;
  }

  if (err) {
    for (size_t i = 0; i < size; i++) {
      if (ptr[i] != nullptr) {
        free(ptr[i]);
      }
    }
    free(ptr);
    return nullptr;
  }
  return ptr;
}

}  // namespace utils
}  // namespace mindspore
#endif  // LATEBUS_PROTOC_UTILS_H
