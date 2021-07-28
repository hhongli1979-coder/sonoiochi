/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: string utility functions
 * Author: w00307748
 * Create: 2019-2-14
 */

#ifndef HASEN_STRING_UTILS_H
#define HASEN_STRING_UTILS_H

#include <string>
#include <vector>
#include "async/option.h"

namespace mindspore {
namespace strings {

const std::string STR_WHITESPACE = " \t\n\r";
const std::string STR_TRUE = std::string("true");
const std::string STR_FALSE = std::string("false");

// Flags indicating how 'remove' or 'trim' should operate.
enum Mode { PREFIX, SUFFIX, ANY };

std::vector<std::string> Tokenize(const std::string &s, const std::string &delims, const size_t maxTokens = 0);

std::vector<std::string> Split(const std::string &str, const std::string &pattern, size_t maxTokens = 0);

std::string &Trim(std::string &from, Mode mode = ANY, const std::string &chars = STR_WHITESPACE);

template <typename T>
Option<std::string> ToString(T t) {
  std::ostringstream out;
  out << t;
  if (!out.good()) {
    return Option<std::string>(MindrtNone());
  }

  return Option<std::string>(out.str());
}

inline Option<std::string> ToString(bool value) { return Option<std::string>(value ? STR_TRUE : STR_FALSE); }

// to judge whether a string is starting with  prefix
// for example: "hello world" is starting with "hello"
bool StartsWithPrefix(const std::string &source, const std::string &prefix);

std::string Remove(const std::string &from, const std::string &subStr, Mode mode = ANY);

}  // namespace strings
}  // namespace mindspore
#endif
