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

#include "utils/string_utils.h"
namespace mindspore {
namespace strings {
std::vector<std::string> Tokenize(const std::string &s, const std::string &delims, const size_t maxTokens) {
  std::vector<std::string> strVec;
  size_t loopIndex = 0;

  for (;;) {
    size_t nonDelim = s.find_first_not_of(delims, loopIndex);

    if (nonDelim == std::string::npos) {
      break;  // No valid content left
    }

    size_t delim = s.find_first_of(delims, nonDelim);

    // This is the last token, or enough tokens found.
    if (delim == std::string::npos || (maxTokens > 0 && strVec.size() == maxTokens - 1)) {
      strVec.push_back(s.substr(nonDelim));
      break;
    }

    strVec.push_back(s.substr(nonDelim, delim - nonDelim));
    loopIndex = delim;
  }

  return strVec;
}

std::vector<std::string> Split(const std::string &str, const std::string &pattern, const size_t maxTokens) {
  std::string::size_type pos;
  std::vector<std::string> result;
  std::string tmpStr(str + pattern);
  std::string::size_type size = tmpStr.size();
  size_t vecSize = 0;
  // if max vector size ==1, then return source
  if (maxTokens == 1) {
    result.push_back(str);
    return result;
  }
  for (std::string::size_type i = 0; i < size; i++) {
    pos = tmpStr.find(pattern, i);
    if (pos < size) {
      std::string s = tmpStr.substr(i, pos - i);
      result.push_back(s);
      i = pos + pattern.size() - 1;
      vecSize++;
      // if has maxsize and reach maxsize, then push the rest and break;
      if (maxTokens > 0 && vecSize >= maxTokens - 1 && pos < str.length()) {
        result.push_back(str.substr(i + 1));
        break;
      }
    }
  }
  return result;
}

std::string &Trim(std::string &s, Mode mode, const std::string &chars) {
  size_t start = 0;
  // set start pos
  if (mode == ANY || mode == PREFIX) {
    start = s.find_first_not_of(chars);
  }
  // if s contains only chars in chars
  if (start == std::string::npos) {
    s.clear();
    return s;
  }
  size_t length = std::string::npos;
  // set end pos
  if (mode == ANY || mode == SUFFIX) {
    length = s.find_last_not_of(chars) + 1 - start;
  }
  s = s.substr(start, length);
  return s;
}

bool StartsWithPrefix(const std::string &source, const std::string &prefix) {
  if (source.length() < prefix.length()) {
    return false;
  }

  return (source.compare(0, prefix.length(), prefix) == 0);
}

std::string Remove(const std::string &from, const std::string &subStr, Mode mode) {
  std::string result = from;
  if (mode == PREFIX) {
    if (StartsWithPrefix(from, subStr)) {
      result = from.substr(subStr.size());
    }
  } else if (mode == SUFFIX) {
    if (from.rfind(subStr) == from.size() - subStr.size()) {
      result = from.substr(0, from.size() - subStr.size());
    }
  } else {
    size_t index;
    while ((index = result.find(subStr)) != std::string::npos) {
      result = result.erase(index, subStr.size());
    }
  }
  return result;
}

}  // namespace strings
}  // namespace mindspore
