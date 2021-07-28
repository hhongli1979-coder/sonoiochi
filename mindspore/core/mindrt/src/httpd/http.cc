/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http
 * Author: j00228908
 * Create: 2019-1-2
 */

#include <climits>
#include <sstream>
#include "iomgr/socket_operate.h"
#include "httpd/http.h"
#include "include/mindrt.h"

#include "async/status.h"
#include "async/try.h"
#include "utils/string_utils.h"
#include "include/mindrt.hpp"

using namespace std;

namespace mindspore {
namespace http {
bool ParseDomainUrl(const std::string &urlFrom, string &schemeString, string &hostData, uint16_t &portData,
                    string &pathString) {
  size_t schemeIndex = urlFrom.find("://");
  if (schemeIndex == string::npos) {
    return false;
  }

  schemeString = urlFrom.substr(0, schemeIndex);
  if (schemeString != HTTP_SCHEME && schemeString != HTTPS_SCHEME) {
    return false;
  }

  const size_t schemeDelimiterSize = 3;
  const string fullPath = urlFrom.substr(schemeIndex + schemeDelimiterSize);

  size_t pathIndex = fullPath.find_first_of('/');
  if (pathIndex == std::string::npos) {
    return false;
  }

  // separate into hostString and pathString
  string hostString = fullPath;
  pathString = "/";
  if (pathIndex != string::npos) {
    hostString = hostString.substr(0, pathIndex);
    pathString = fullPath.substr(pathIndex);
  }

  if (hostString.empty()) {
    return false;
  }

  portData = SocketOperate::GetPort(hostString);
  if (portData == 0) {
    return false;
  }

  hostData = SocketOperate::GetIP(hostString);
  if (hostData.empty()) {
    return false;
  }
  return true;
}

Try<URL> URL::Decode(const std::string &urlFrom, bool domainDecode) {
  string schemeString;
  string hostData;
  uint16_t portData;
  string pathString;

  if (domainDecode) {
    if (!ParseDomainUrl(urlFrom, schemeString, hostData, portData, pathString)) {
      return Try<URL>(Failure(MindrtStatus::KERROR));
    }
  } else {
    if (urlFrom.find("/") != 0) {
      return Try<URL>(Failure(MindrtStatus::KERROR));
    }

    // NOTE : use mindrt ip and port instead
    schemeString = GetMindrtAddress().scheme;
    hostData = GetMindrtAddress().ip;
    portData = GetMindrtAddress().port;
    pathString = urlFrom;
  }

  // handle path
  string pathData;
  Try<unordered_map<string, string>> queryData;
  size_t queryIndex = pathString.find_first_of('?');
  if (queryIndex != std::string::npos) {
    pathData = pathString.substr(0, queryIndex);
    string queryString = pathString.substr(queryIndex + 1);
    // handle query
    queryData = http::query::Decode(queryString);
  } else {
    pathData = pathString;
  }

  if (queryData.IsOK()) {
    return Try<URL>(URL(schemeString, hostData, portData, pathData, queryData.Get()));
  } else {
    return Try<URL>(URL(schemeString, hostData, portData, pathData));
  }
}

Try<string> Decode(const string &queryString) {
  std::ostringstream queryStream;
  for (size_t index = 0; index < queryString.length(); ++index) {
    if (queryString[index] == '%') {
      // we expect two Hexadecimal number behind '%', as '%XX'
      const size_t hexShiftFirst = 1;
      const size_t hexShiftLast = 2;
      if (index + hexShiftLast >= queryString.length()) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "decode query
        //        failed]%s",
        //                            "query string:%s", queryString.c_str());
        return Try<string>(Failure(MindrtStatus::KERROR));
      }

      if (!isxdigit(queryString[index + hexShiftFirst]) || !isxdigit(queryString[index + hexShiftLast])) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "decode query
        //        failed]%s",
        //                            "query string:%s", queryString.c_str());
        return Try<string>(Failure(MindrtStatus::KERROR));
      }

      // convert from '%XX' to char
      unsigned long hexValue;
      istringstream hexStream(queryString.substr(index + hexShiftFirst, hexShiftLast));
      hexStream >> std::hex >> hexValue;
      if (hexValue > UCHAR_MAX) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "decode query
        //        failed]%s",
        //                            "query string:%s", queryString.c_str());
        return Try<string>(Failure(MindrtStatus::KERROR));
      }

      queryStream << static_cast<unsigned char>(hexValue);
      index += hexShiftLast;
    } else if (queryString[index] == '+') {
      // convert from '+' to ' '
      queryStream << ' ';
    } else {
      queryStream << queryString[index];
    }
  }
  return Try<string>(queryStream.str());
}

namespace query {
Try<unordered_map<string, string>> Decode(const string &query) {
  unordered_map<string, string> queryMap;
  const vector<string> tokens = strings::Tokenize(query, ",&");
  vector<string>::const_iterator iter;
  for (iter = tokens.begin(); iter != tokens.end(); ++iter) {
    const vector<string> queryPairs = strings::Split(*iter, "=");
    if (queryPairs.size() > 0) {
      // begin to decode query field and query value
      Try<string> field = http::Decode(queryPairs[0]);
      if (field.IsError()) {
        return Try<unordered_map<string, string>>(Failure(MindrtStatus::KERROR));
      }

      if (queryPairs.size() == 1) {
        // by default, value is empty string
        queryMap[field.Get()] = "";
      } else {
        Try<string> value = http::Decode(queryPairs[1]);
        if (value.IsError()) {
          return Try<unordered_map<string, string>>(Failure(MindrtStatus::KERROR));
        }

        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "decode query]%s",
        //                            "key:%s,value:%s", field.Get().c_str(), value.Get().c_str());
        queryMap[field.Get()] = value.Get();
      }
    }
  }
  return Try<unordered_map<string, string>>(queryMap);
}
}  // namespace query
}  // namespace http
};  // namespace mindspore
