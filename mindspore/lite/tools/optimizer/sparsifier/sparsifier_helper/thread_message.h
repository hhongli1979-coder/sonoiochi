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
#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_THREAD_MESSAGE_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_THREAD_MESSAGE_H_
#include <string>
namespace mindspore {
namespace opt {
enum MessageType {
  kNoneType,
  kCallFunc,
  kUpdateOutTensor,
  kOneIterationEnd,
  kAllIterationEnd,
  kShutDown,
};

inline const char *const *EnumNameMessageType() {
  static const char *const names[] = {
    "NoneType",
    "CallFunc",
    "UpdateOutTensor",
    "OneIterationEnd",
    "AllIterationEnd",
    "ShutDown",
    nullptr
  };
  return names;
}

inline const char *EnumNameMessageType(MessageType message_type) {
  if (message_type < kNoneType || message_type > kShutDown) return "";
  const auto index = static_cast<size_t>(message_type);
  return EnumNameMessageType()[index];
}

enum FuncType {
  kNoneFunc,
  kInfer,
  kCalculateBasic,
  kCalculateSparsify,
  kWeightUpdate
};

inline const char *const *EnumNameFuncType() {
  static const char *const names[] = {
    "NoneFunc",
    "Infer",
    "CalculateBasic",
    "CalculateSparsify",
    "WeightUpdate",
    nullptr
  };
  return names;
}

inline const char *EnumNameFuncType(FuncType func_type) {
  if (func_type < kNoneFunc || func_type > kWeightUpdate) return "";
  const size_t index = static_cast<size_t>(func_type);
  return EnumNameFuncType()[index];
}
enum MessageSender {
  kNoneSender,
  kMain,
  kTeacher,
  kStudent,
  kCalculator,
};
inline const char *const *EnumNameSender() {
  static const char *const names[] = {
    "NoneSender",
    "Main",
    "Teacher",
    "Student",
    "Calculator",
    nullptr
  };
  return names;
}

inline const char *EnumNameSender(MessageSender sender) {
  if (sender < kNoneSender || sender > kCalculator) return "";
  const size_t index = static_cast<size_t>(sender);
  return EnumNameSender()[index];
}

struct ThreadMessage {
  MessageSender sender_ = kNoneSender;
  MessageType message_type_ = kNoneType;
  FuncType func_type_ = kNoneFunc;
  std::string args{};
  std::string ToString() const {
    return "From " + std::string(EnumNameSender(sender_)) + " send " + std::string(EnumNameMessageType(message_type_))
      + " of function name " + std::string(EnumNameFuncType(func_type_)) + " args: " + args;
  }
};

}  // namespace opt
}  // namespace mindspore


#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_THREAD_MESSAGE_H_
