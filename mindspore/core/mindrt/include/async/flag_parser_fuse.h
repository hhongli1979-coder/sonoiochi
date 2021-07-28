/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: parse flags
 * Author: W00197707
 * Create: 2019-2-28
 */

#ifndef __LITEBUS_FLAG_PARSE_HPP__
#define __LITEBUS_FLAG_PARSE_HPP__

#include <functional>
#include <map>
#include <string>
#include "async/common.h"
#include "async/option.h"
#include "async/try.h"

namespace mindspore {

namespace flag {

struct FlagInfo;

class FlagParser {
 public:
  FlagParser() { AddFlag(&FlagParser::help, "help", "print usage message", false); }

  virtual ~FlagParser() = default;

  // only support read flags from command line
  mindspore::Option<std::string> ParseFlags(int argc, const char *const *argv, bool supportUnknown = false,
                                            bool supportDuplicate = false);

  std::string Usage(const mindspore::Option<std::string> &usgMsg = mindspore::Option<std::string>()) const;

  template <typename Flags, typename T1, typename T2>
  void AddFlag(T1 *t1, const std::string &flagName, const std::string &helpInfo, const T2 *t2);
  template <typename Flags, typename T1, typename T2>
  void AddFlag(T1 *t1, const std::string &flagName, const std::string &helpInfo, const T2 &t2);

  // non-Option type fields in class
  template <typename Flags, typename T1, typename T2>
  void AddFlag(T1 Flags::*t1, const std::string &flagName, const std::string &helpInfo, const T2 *t2);

  template <typename Flags, typename T1, typename T2>
  void AddFlag(T1 Flags::*t1, const std::string &flagName, const std::string &helpInfo, const T2 &t2);

  template <typename Flags, typename T>
  void AddFlag(T Flags::*t, const std::string &flagName, const std::string &helpInfo);

  // Option-type fields
  template <typename Flags, typename T>
  void AddFlag(mindspore::Option<T> Flags::*t, const std::string &flagName, const std::string &helpInfo);
  bool help{};

 protected:
  template <typename Flags>
  void AddFlag(std::string Flags::*t1, const std::string &flagName, const std::string &helpInfo, const char *t2) {
    AddFlag(t1, flagName, helpInfo, std::string(t2));
  }

  std::string binName;
  mindspore::Option<std::string> usageMsg;

 private:
  struct FlagInfo {
    std::string flagName;
    bool isRequired;
    bool isBoolean;
    std::string helpInfo;
    bool isParsed;
    std::function<mindspore::Option<mindspore::Nothing>(FlagParser *, const std::string &)> parse;
  };

  inline void AddFlag(const FlagInfo &flag);

  // construct a temporary flag
  template <typename Flags, typename T>
  void ConstructFlag(mindspore::Option<T> Flags::*t, const std::string &flagName, const std::string &helpInfo,
                     FlagInfo &flag);

  // construct a temporary flag
  template <typename Flags, typename T1>
  void ConstructFlag(T1 Flags::*t1, const std::string &flagName, const std::string &helpInfo, FlagInfo &flag);

  // convert to string
  template <typename Flags, typename T>
  mindspore::Option<std::string> ConvertToString(T Flags::*t, const FlagParser &base);

  mindspore::Option<std::string> InnerParseFlag(const std::pair<std::string, mindspore::Option<std::string>> &keyValue,
                                                bool &opaque);

  mindspore::Option<std::string> InnerParseFlags(std::multimap<std::string, mindspore::Option<std::string>> &values,
                                                 bool supportUnknow = false, bool supportDuplicate = false);

  mindspore::Option<std::string> CheckParseArgs(int argc, const char *const *argv) const;

  std::map<std::string, FlagInfo> flags;
};

}  // namespace flag
}  // namespace mindspore

#endif /* FLAG_PARSE_HPP__ */
