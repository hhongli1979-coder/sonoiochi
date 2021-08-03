/*
 * Copyright(c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http decoder
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef LITEBUS_HTTP_DECODER
#define LITEBUS_HTTP_DECODER

#include <deque>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include "httpd/http.h"
#include "httpd/http_parser.h"
namespace mindspore {
namespace http_parsing {
constexpr int SUCCESS = 0;
constexpr int FAILURE = 1;
}  // namespace http_parsing

class ResponseDecoder : public http::HttpParser {
 public:
  ResponseDecoder();
  ResponseDecoder(const ResponseDecoder &) = delete;
  ResponseDecoder &operator=(const ResponseDecoder &) = delete;

  ~ResponseDecoder();

  std::deque<http::Response *> Decode(const char *data, size_t length, bool flgEOF = false);

 protected:
  virtual void HandleMessageBegin();

  virtual void HandleUrl(const char *data, size_t length);

  virtual void HandleHeaderField(const char *data, size_t length);

  virtual void HandleHeaderValue(const char *data, size_t length);

  virtual int HandleHeadersComplete();

  virtual void HandleBody(const char *data, size_t length);

  virtual int HandleMessageComplete();

 private:
  http::Response *response;

  std::deque<http::Response *> responses;
};

class RequestDecoder : public http::HttpParser {
 public:
  explicit RequestDecoder();
  RequestDecoder(const RequestDecoder &) = delete;
  RequestDecoder &operator=(const RequestDecoder &) = delete;
  ~RequestDecoder();

  std::deque<http::Request *> Decode(const char *data, size_t length);

 protected:
  virtual void HandleMessageBegin();

  virtual void HandleUrl(const char *data, size_t length);

  virtual void HandleHeaderField(const char *data, size_t length);

  virtual void HandleHeaderValue(const char *data, size_t length);

  virtual int HandleHeadersComplete();

  virtual void HandleBody(const char *data, size_t length);

  virtual int HandleMessageComplete();

 private:
  std::string query;
  std::string url;

  http::Request *request;

  std::deque<http::Request *> requests;
};

}  // namespace mindspore

#endif  // __LITEBUS_HTTP_DECODER__
