/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: parse flags
 * Author: W00197707
 * Create: 2019-2-28
 */

#ifndef __LITEBUS_FLAG_PARSER_IMPL_HPP__
#define __LITEBUS_FLAG_PARSER_IMPL_HPP__

#include <iostream>
#include "async/failure.h"
#include "async/flag_parser_fuse.h"
#include "async/option.h"
#include "async/try.h"
#include "utils/string_utils.h"

namespace mindspore {
namespace internal {
template <typename T>
inline Option<T> GenericParseValue(const std::string &value) {
  T ret;
  std::istringstream input(value);
  input >> ret;

  if (input && input.eof()) {
    return Option<T>(ret);
  }

  return Option<T>(MindrtNone());
}

template <>
inline Option<std::string> GenericParseValue(const std::string &value) {
  return Option<std::string>(value);
}

template <>
inline Option<bool> GenericParseValue(const std::string &value) {
  if (value == "true") {
    return Option<bool>(true);
  } else if (value == "false") {
    return Option<bool>(false);
  }
  return Option<bool>(MindrtNone());
}

}  // namespace internal

namespace flag {

// forward declaration
struct FlagInfo;

// convert to string
template <typename Flags, typename T>
Option<std::string> ConvertToString(T Flags::*t, const FlagParser &baseFlag) {
  const Flags *flag = dynamic_cast<Flags *>(&baseFlag);
  if (flag != nullptr) {
    return std::to_string(flag->*t);
  }

  return Option<std::string>(MindrtNone());
}

// construct for a Option-type flag
template <typename Flags, typename T>
void FlagParser::ConstructFlag(Option<T> Flags::*t1, const std::string &flagName, const std::string &helpInfo,
                               FlagInfo &flag) {
  flag.flagName = flagName;
  flag.helpInfo = helpInfo;
  flag.isBoolean = typeid(T) == typeid(bool);
  flag.isParsed = false;
}

// construct a temporary flag
template <typename Flags, typename T>
void FlagParser::ConstructFlag(T Flags::*t1, const std::string &flagName, const std::string &helpInfo, FlagInfo &flag) {
  flag.flagName = flagName;
  flag.helpInfo = helpInfo;
  flag.isBoolean = typeid(T) == typeid(bool);
  flag.isParsed = false;
}

inline void FlagParser::AddFlag(const FlagInfo &flagItem) { flags[flagItem.flagName] = flagItem; }

template <typename Flags, typename T>
void FlagParser::AddFlag(T Flags::*t, const std::string &flagName, const std::string &helpInfo) {
  AddFlag(t, flagName, helpInfo, static_cast<const T *>(nullptr));
}

template <typename Flags, typename T1, typename T2>
void FlagParser::AddFlag(T1 Flags::*t1, const std::string &flagName, const std::string &helpInfo, const T2 &t2) {
  AddFlag(t1, flagName, helpInfo, &t2);
}

// just for test
template <typename Flags, typename T1, typename T2>
void AddFlag(T1 *t1, const std::string &flagName, const std::string &helpInfo, const T2 &t2) {
  AddFlag(t1, flagName, helpInfo, &t2);
}

template <typename Flags, typename T1, typename T2>
void FlagParser::AddFlag(T1 *t1, const std::string &flagName, const std::string &helpInfo, const T2 *t2) {
  if (t1 == nullptr) {
    return;
  }

  FlagInfo flagItem;

  // flagItem is as a output parameter
  ConstructFlag(t1, flagName, helpInfo, flagItem);
  flagItem.parse = [t1](FlagParser *base, const std::string &value) -> Option<Nothing> {
    if (base != nullptr) {
      Option<T1> ret = internal::GenericParseValue<T1>(value);
      if (ret.IsNone()) {
        return Option<T1>(MindrtNone());
      } else {
        *t1 = ret.Get();
      }
    }
    return Option<Nothing>(Nothing());
  };

  if (t2 != nullptr) {
    flagItem.isRequired = false;
    *t1 = *t2;
  }

  flagItem.helpInfo +=
    helpInfo.size() > 0 && helpInfo.find_last_of("\n\r") != helpInfo.size() - 1 ? " (default: " : "(default: ";
  if (t2) {
    flagItem.helpInfo += mindspore::strings::ToString(*t2).Get();
  }
  flagItem.helpInfo += ")";

  // add this flag to a std::map
  AddFlag(flagItem);
}

template <typename Flags, typename T1, typename T2>
void FlagParser::AddFlag(T1 Flags::*t1, const std::string &flagName, const std::string &helpInfo, const T2 *t2) {
  if (t1 == nullptr) {
    return;
  }

  Flags *flag = dynamic_cast<Flags *>(this);
  if (flag == nullptr) {
    return;
  }

  FlagInfo flagItem;

  // flagItem is as a output parameter
  ConstructFlag(t1, flagName, helpInfo, flagItem);
  flagItem.parse = [t1](FlagParser *base, const std::string &value) -> Option<Nothing> {
    Flags *flag = dynamic_cast<Flags *>(base);
    if (base != nullptr) {
      Option<T1> ret = internal::GenericParseValue<T1>(value);
      if (ret.IsNone()) {
        return Option<Nothing>(MindrtNone());
      } else {
        flag->*t1 = ret.Get();
      }
    }

    return Option<Nothing>(Nothing());
  };

  if (t2 != nullptr) {
    flagItem.isRequired = false;
    flag->*t1 = *t2;
  } else {
    flagItem.isRequired = true;
  }

  flagItem.helpInfo +=
    helpInfo.size() > 0 && helpInfo.find_last_of("\n\r") != helpInfo.size() - 1 ? " (default: " : "(default: ";
  if (t2) {
    flagItem.helpInfo += mindspore::strings::ToString(*t2).Get();
  }
  flagItem.helpInfo += ")";

  // add this flag to a std::map
  AddFlag(flagItem);
}

// option-type add flag
template <typename Flags, typename T>
void FlagParser::AddFlag(Option<T> Flags::*t, const std::string &flagName, const std::string &helpInfo) {
  if (t == nullptr) {
    return;
  }

  Flags *flag = dynamic_cast<Flags *>(this);
  if (flag == nullptr) {
    return;
  }
  FlagInfo flagItem;
  // flagItem is as a output parameter
  ConstructFlag(t, flagName, helpInfo, flagItem);
  flagItem.isRequired = false;
  flagItem.parse = [t](FlagParser *base, const std::string &value) -> Option<Nothing> {
    auto *flag = dynamic_cast<Flags *>(base);
    if (base != nullptr) {
      Option<T> ret = internal::GenericParseValue<T>(value);
      if (ret.IsNone()) {
        return Option<T>(MindrtNone());
      } else {
        flag->*t = Some(ret.Get());
      }
    }
    return Option<Nothing>(Nothing());
  };
  // add this flag to a std::map
  AddFlag(flagItem);
}

}  // namespace flag
}  // namespace mindspore
#endif
