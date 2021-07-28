/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: parse flags
 * Author: W00197707
 * Create: 2019-2-28
 */

#include <iostream>

#include "async/failure.h"
#include "async/flag_parser_fuse.h"
#include "async/flag_parser_fuse_impl.h"
#include "async/option.h"
#include "async/try.h"
#include "utils/string_utils.h"
#include "utils/os_utils.h"

namespace mindspore {

namespace flag {

// forward declaration
struct FlagInfo;
using std::string;

mindspore::Option<std::string> FlagParser::CheckParseArgs(int argc, const char *const *argv) const {
  const int ARGS_MAX_NUM = 2048;
  if (argc > ARGS_MAX_NUM) {
    std::string errLog = "Failed: args number is beyond 2048";
    return mindspore::Option<std::string>(errLog);
  }

  const uint32_t ARGS_MAX_CAPS = 104857600;  // 100M
  uint32_t argsTotalCaps = 0;
  uint32_t argsTmpCaps = 0;
  for (int i = 0; i < argc; i++) {
    std::string argvTmp = argv[i];
    argsTmpCaps = argsTotalCaps;
    argsTotalCaps += argvTmp.size();
    if (argsTotalCaps - argvTmp.size() != argsTmpCaps) {
      std::string errLog = "Failed: args overflow";
      return mindspore::Option<std::string>(errLog);
    }
    if (argsTotalCaps > ARGS_MAX_CAPS) {
      std::string errLog = "Failed: args total capacity is beyond 100Mb";
      return mindspore::Option<std::string>(errLog);
    }
  }
  return mindspore::Option<std::string>(mindspore::MindrtNone());
}

// parse flags read from command line
mindspore::Option<std::string> FlagParser::ParseFlags(int argc, const char *const *argv, bool supportUnknown,
                                                      bool supportDuplicate) {
  mindspore::Option<std::string> ret = CheckParseArgs(argc, argv);
  if (ret.IsSome()) {
    return mindspore::Option<std::string>(ret.Get());
  }

  const int FLAG_PREFIX_LEN = 2;
  // Get binary name
  binName = os::GetFileName(argv[0]);

  std::multimap<std::string, mindspore::Option<std::string>> keyValues;
  for (int i = 1; i < argc; i++) {
    std::string tmp = argv[i];
    const std::string flagItem(strings::Trim(tmp));

    // a valid flag should look like this : --no-key or --key or --key=value
    if (flagItem == "--") {
      break;
    }

    if (!strings::StartsWithPrefix(flagItem, "--")) {
      continue;
    }

    std::string key;
    mindspore::Option<std::string> value = mindspore::Option<std::string>(mindspore::MindrtNone());
    size_t pos = flagItem.find_first_of("=");

    // as --no-key or --key, we set key with the characters after '--'
    if (pos == std::string::npos) {
      key = flagItem.substr(FLAG_PREFIX_LEN);
    } else {
      // as --key=value, we set key with the characters from '--' to '=', and set
      // value with the characters after '='
      key = flagItem.substr(FLAG_PREFIX_LEN, pos - FLAG_PREFIX_LEN);
      value = mindspore::Option<std::string>(flagItem.substr(pos + 1));
    }

    keyValues.emplace(std::pair<std::string, mindspore::Option<std::string>>(key, value));
  }

  ret = InnerParseFlags(keyValues);
  if (ret.IsSome()) {
    return mindspore::Option<std::string>(ret.Get());
  }

  return mindspore::Option<std::string>(mindspore::MindrtNone());
}

// Inner parse function
mindspore::Option<std::string> FlagParser::InnerParseFlag(
  const std::pair<std::string, mindspore::Option<std::string>> &keyValue, bool &opaque) {
  const int BOOL_TYPE_FLAG_PREFIX_LEN = 3;
  std::string flagName;
  mindspore::Option<std::string> flagValue = keyValue.second;
  if (strings::StartsWithPrefix(keyValue.first, "no-")) {
    flagName = keyValue.first.substr(BOOL_TYPE_FLAG_PREFIX_LEN);
    opaque = true;
  } else {
    flagName = keyValue.first;
  }
  // try to check whether a flag is stored in flags before;
  // if not found then return a string here, means something is wrong.
  auto item = flags.find(flagName);
  if (item == flags.end()) {
    return mindspore::Option<std::string>(string(flagName + " is not a valid flag"));
  }
  FlagInfo *flag = &(item->second);
  if (flag->isParsed) {
    return mindspore::Option<std::string>("Failed: already parsed flag: " + flagName);
  }
  std::string tmpValue;
  if (!flag->isBoolean) {
    if (opaque) {
      return mindspore::Option<std::string>(flagName + " is not a boolean type");
    }

    if (flagValue.IsNone()) {
      return mindspore::Option<std::string>("No value provided for non-boolean type: " + flagName);
    }

    tmpValue = flagValue.Get();
  } else {
    if (flagValue.IsNone() || flagValue.Get() == "") {
      tmpValue = !opaque ? "true" : "false";
    } else if (!opaque) {
      tmpValue = flagValue.Get();
    } else {
      return mindspore::Option<std::string>(string("Boolean flag can not have non-empty value"));
    }
  }
  // begin to parse value
  mindspore::Option<mindspore::Nothing> ret = flag->parse(this, tmpValue);
  if (ret.IsNone()) {
    return mindspore::Option<std::string>("Failed to parse value for: " + flag->flagName);
  }
  flag->isParsed = true;
  return mindspore::Option<std::string>(mindspore::MindrtNone());
}

// Inner parse function
mindspore::Option<std::string> FlagParser::InnerParseFlags(
  std::multimap<std::string, mindspore::Option<std::string>> &keyValues, bool supportUnknown, bool supportDuplicate) {
  bool opaque = false;

  for (auto keyValue : keyValues) {
    mindspore::Option<std::string> flagParserString = InnerParseFlag(keyValue, opaque);
    if (!flagParserString.IsNone()) {
      return mindspore::Option<std::string>(flagParserString.Get());
    }
  }

  // to check flags not given in command line
  // but added as in constructor
  for (auto &flag : flags) {
    if (flag.second.isRequired && flag.second.isParsed == false) {
      return mindspore::Option<std::string>("Error, value of '" + flag.first + "' not provided");
    }
  }

  return mindspore::Option<std::string>(mindspore::MindrtNone());
}

string &Replaceall(string &str, const string &oldValue, const string &newValue) {
  for (;;) {
    string::size_type pos(0);
    if ((pos = str.find(oldValue)) != string::npos) {
      str.replace(pos, oldValue.length(), newValue);
    } else {
      break;
    }
  }
  return str;
}

std::string FlagParser::Usage(const mindspore::Option<std::string> &usgMsg) const {
  // first line, brief of the usage
  std::string usageString = usgMsg.IsSome() ? usgMsg.Get() + "\n" : "";
  // usage of bin name
  usageString += usageMsg.IsNone() ? "usage: " + binName + " [options]\n" : usageMsg.Get() + "\n";
  // help line of help message, usageLine:message of parametors
  std::string helpLine = "";
  std::string usageLine = "";
  uint32_t i = 0;
  for (auto flag = flags.begin(); flag != flags.end(); ++flag) {
    std::string flagName = flag->second.flagName;
    std::string helpInfo = flag->second.helpInfo;
    // parameter line
    std::string thisLine = flag->second.isBoolean ? " --[no-]" + flagName : " --" + flagName + "=VALUE";
    if (++i < flags.size()) {
      // add parameter help message of each line
      thisLine += " " + helpInfo;
      Replaceall(helpInfo, "\n\r", "\n");
      usageLine += thisLine + "\n";
    } else {
      // brief help message
      helpLine = thisLine + " " + helpInfo + "\n";
    }
  }
  // total usage is brief of usage+ brief of bin + help message + brief of parameters
  return usageString + helpLine + usageLine;
}

}  // namespace flag
}  // namespace mindspore
