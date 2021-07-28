/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http decoder
 * Author: z00356612
 * Create: 2019-1-2
 */

#include "httpd/http_decoder.h"
#include "httpd/http_parser.h"

using mindspore::http::HTTP_INVALID_BODY_LENGTH;
using mindspore::http::HTTP_INVALID_FIELD_LENGTH;
using mindspore::http::HTTP_INVALID_URL_LENGTH;
using mindspore::http::HTTP_INVALID_VALUE_LENGTH;

namespace mindspore {

const unsigned int MAX_HTTP_URL_LENGTH = 2048;
const unsigned int MAX_HTTP_FIELD_LENGTH = 1024;
const unsigned int MAX_HTTP_VALUE_LENGTH = 1024;

// by default, body length must be less than 20M (20*1024*1024)
const unsigned int MAX_HTTP_BODY_LENGTH = 20971520;

static const std::map<uint16_t, mindspore::http::ResponseCode>::value_type g_initValue[] = {
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(100, mindspore::http::CONTINUE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(101, mindspore::http::SWITCHING_PROTOCOLS),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(200, mindspore::http::OK),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(201, mindspore::http::CREATED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(202, mindspore::http::ACCEPTED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(203, mindspore::http::NON_AUTHORITATIVE_INFORMATION),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(204, mindspore::http::NO_CONTENT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(205, mindspore::http::RESET_CONTENT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(206, mindspore::http::PARTIAL_CONTENT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(300, mindspore::http::MULTIPLE_CHOICES),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(301, mindspore::http::MOVED_PERMANENTLY),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(302, mindspore::http::FOUND),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(303, mindspore::http::SEE_OTHER),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(304, mindspore::http::NOT_MODIFIED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(305, mindspore::http::USE_PROXY),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(307, mindspore::http::TEMPORARY_REDIRECT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(400, mindspore::http::BAD_REQUEST),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(401, mindspore::http::UNAUTHORIZED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(402, mindspore::http::PAYMENT_REQUIRED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(403, mindspore::http::FORBIDDEN),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(404, mindspore::http::NOT_FOUND),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(405, mindspore::http::METHOD_NOT_ALLOWED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(406, mindspore::http::NOT_ACCEPTABLE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(407, mindspore::http::PROXY_AUTHENTICATION_REQUIRED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(408, mindspore::http::REQUEST_TIMEOUT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(409, mindspore::http::CONFLICT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(410, mindspore::http::GONE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(411, mindspore::http::LENGTH_REQUIRED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(412, mindspore::http::PRECONDITION_FAILED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(413, mindspore::http::REQUEST_ENTITY_TOO_LARGE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(414, mindspore::http::REQUEST_URI_TOO_LARGE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(415, mindspore::http::UNSUPPORTED_MEDIA_TYPE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(416, mindspore::http::REQUESTED_RANGE_NOT_SATISFIABLE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(417, mindspore::http::EXPECTATION_FAILED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(428, mindspore::http::PRECONDITION_REQUIRED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(429, mindspore::http::TOO_MANY_REQUESTS),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(431, mindspore::http::REQUEST_HEADER_FIELDS_TOO_LARGE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(500, mindspore::http::INTERNAL_SERVER_ERROR),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(501, mindspore::http::NOT_IMPLEMENTED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(502, mindspore::http::BAD_GATEWAY),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(503, mindspore::http::SERVICE_UNAVAILABLE),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(504, mindspore::http::GATEWAY_TIMEOUT),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(505, mindspore::http::HTTP_VERSION_NOT_SUPPORTED),
  std::map<uint16_t, mindspore::http::ResponseCode>::value_type(511, mindspore::http::NETWORK_AUTHENTICATION_REQUIRED)};

std::map<uint16_t, mindspore::http::ResponseCode> g_toResponse(g_initValue, g_initValue + sizeof(g_initValue) /
                                                                                            sizeof(g_initValue[0]));
namespace http_parsing {

bool OverWaitSize(http::HttpParserStatus parserStatus, unsigned int strSize) {
  bool reachSize = false;
  switch (parserStatus) {
    case http::HttpParserStatus::S_REQUEST_URL_START:
    case http::HttpParserStatus::S_REQUEST_URL:
      reachSize = strSize > MAX_HTTP_URL_LENGTH;
      break;
    case http::HttpParserStatus::S_BODY_START:
    case http::HttpParserStatus::S_BODY:
    case http::HttpParserStatus::S_BODY_STRING_START:
    case http::HttpParserStatus::S_BODY_STRING:
      reachSize = strSize > MAX_HTTP_BODY_LENGTH;
      break;
    case http::HttpParserStatus::S_HEADERS_FIELD_START:
    case http::HttpParserStatus::S_HEADERS_FIELD:
      reachSize = strSize > MAX_HTTP_FIELD_LENGTH;
      break;
    case http::HttpParserStatus::S_HEADERS_VALUE_START:
    case http::HttpParserStatus::S_HEADERS_VALUE:
      reachSize = strSize > MAX_HTTP_VALUE_LENGTH;
      break;
    default:
      break;
  }
  return reachSize;
}
}  // namespace http_parsing

/* ResponseDecoder */
ResponseDecoder::ResponseDecoder() : response(nullptr), responses(std::deque<http::Response *>()) { Initialize(); }

ResponseDecoder::~ResponseDecoder() {
  if (response != nullptr) {
    delete response;
    response = nullptr;
  }

  for (unsigned i = 0; i < responses.size(); i++) {
    if (responses[i] != nullptr) {
      delete responses[i];
      responses[i] = nullptr;
    }
  }
  responses.clear();
}

std::deque<http::Response *> ResponseDecoder::Decode(const char *data, size_t length, bool flgEOF) {
  size_t parsed = Parse(data, length);
  bool bigSize = http_parsing::OverWaitSize(GetParserStatus(), GetWaitStrSize());
  if (parsed != length || bigSize) {
    // http::HttpParserError paserError = GetErrorCode();
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "parse data fail]%s.",
    //                        "parsedSize=%zd, length=%zd, parseError=%d,bigSize=%d", parsed, length, paserError,
    //                        bigSize);

    failure = true;
  }

  if (flgEOF) {
    parsed = Parse("", 0);
  }

  if (!responses.empty()) {
    std::deque<http::Response *> result = responses;
    responses.clear();
    return result;
  }

  return std::deque<http::Response *>();
}

void ResponseDecoder::HandleMessageBegin() {
  // http attack
  if (failure) {
    UpdateError(HTTP_INVALID_BODY_LENGTH);
    return;
  }

  header = HEADER_FIELD;
  field.clear();
  value.clear();
  response = new (std::nothrow) http::Response(http::CONTINUE);
  // BUS_OOM_EXIT(response);
  response->headers.clear();
  response->body.clear();
}

void ResponseDecoder::HandleUrl(const char *data, size_t length) {
  // null
}

void ResponseDecoder::HandleHeaderField(const char *data, size_t length) {
  //  CHECK_NOTNULL(response);

  if (header != HEADER_FIELD) {
    if (!field.empty()) {
      response->headers[field] = value;
    }
    field.clear();
    value.clear();
  }

  size_t endPoint = length >= 1 ? length - 1 : 0;
  field = GetWaitString();

  // http attack
  if ((field.size() + endPoint) > MAX_HTTP_FIELD_LENGTH) {
    UpdateError(HTTP_INVALID_FIELD_LENGTH);
    return;
  }

  field.append(data, endPoint);
  header = HEADER_FIELD;
}

void ResponseDecoder::HandleHeaderValue(const char *data, size_t length) {
  // CHECK_NOTNULL(response);

  std::string headerWaitString = GetWaitString();

  // http attack
  if ((value.size() + headerWaitString.size() + length) > MAX_HTTP_FIELD_LENGTH) {
    UpdateError(HTTP_INVALID_VALUE_LENGTH);
    return;
  }

  value.append(headerWaitString);
  value.append(data, length);
  header = HEADER_VALUE;
}

int ResponseDecoder::HandleHeadersComplete() {
  // CHECK_NOTNULL(response);
  if (!field.empty()) {
    response->headers[field] = value;
  }
  field.clear();
  value.clear();

  return http_parsing::SUCCESS;
}

void ResponseDecoder::HandleBody(const char *data, size_t length) {
  // CHECK_NOTNULL(response);

  std::string bodyWaitString = GetWaitString();

  // http attack
  if ((response->body.size() + bodyWaitString.size() + length) > MAX_HTTP_BODY_LENGTH) {
    //  BUS_LOG(INFO) << "Response body is too large !";
    failure = true;
    return;
  }

  response->body.append(bodyWaitString);
  response->body.append(data, length);
}

int ResponseDecoder::HandleMessageComplete() {
  // CHECK_NOTNULL(response);

  uint16_t statusCode = GetStatusCode();
  auto iterCode = g_toResponse.find(statusCode);
  if (g_toResponse.end() != iterCode) {
    response->retCode = g_toResponse[statusCode];
  } else {
    failure = true;
    return http_parsing::FAILURE;
  }

  if (failure) {
    delete response;
    response = nullptr;
  } else {
    responses.push_back(response);
    response = nullptr;
  }

  return http_parsing::SUCCESS;
}

/* RequestDecoder */
RequestDecoder::RequestDecoder() : request(nullptr), requests(std::deque<http::Request *>()) { Initialize(); }

RequestDecoder::~RequestDecoder() {
  if (request != nullptr) {
    delete request;
    request = nullptr;
  }

  for (unsigned i = 0; i < requests.size(); i++) {
    if (requests[i] != nullptr) {
      delete requests[i];
      requests[i] = nullptr;
    }
  }
  requests.clear();
}

std::deque<http::Request *> RequestDecoder::Decode(const char *data, size_t length) {
  size_t parsed = Parse(data, length);
  bool bigSize = http_parsing::OverWaitSize(GetParserStatus(), GetWaitStrSize());
  if (parsed != length || bigSize) {
    // http::HttpParserError paserError = GetErrorCode();
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "parse data fail]%s.",
    //                        "parsedSize=%zd, length=%zd, parseError=%d, bigsize=%d", parsed, length, paserError,
    //                        bigSize);

    failure = true;
  }

  if (!requests.empty()) {
    std::deque<http::Request *> result = requests;
    requests.clear();
    return result;
  }

  return std::deque<http::Request *>();
}

void RequestDecoder::HandleMessageBegin() {
  // http attack
  if (failure) {
    UpdateError(HTTP_INVALID_BODY_LENGTH);
    return;
  }

  header = HEADER_FIELD;
  field.clear();
  value.clear();
  query.clear();
  url.clear();
  request = new (std::nothrow) http::Request();
  // BUS_OOM_EXIT(request);
}

void RequestDecoder::HandleUrl(const char *data, size_t length) {
  size_t endPoint = length >= 1 ? length - 1 : 0;
  url = GetWaitString();

  // http attack
  if ((url.size() + endPoint) > MAX_HTTP_URL_LENGTH) {
    UpdateError(HTTP_INVALID_URL_LENGTH);
    return;
  }

  url.append(data, endPoint);

  Try<http::URL> tUrl = http::URL::Decode(url, url[0] != '/');
  if (tUrl.IsError()) {
    UpdateError(http::HTTP_INVALID_URL);
    return;
  }
}

void RequestDecoder::HandleHeaderField(const char *data, size_t length) {
  if (header != HEADER_FIELD) {
    if (!field.empty()) {
      request->headers[field] = value;
    }
    field.clear();
    value.clear();
  }
  size_t endPoint = length >= 1 ? length - 1 : 0;
  field = GetWaitString();

  // http attack
  if ((field.size() + endPoint) > MAX_HTTP_FIELD_LENGTH) {
    UpdateError(HTTP_INVALID_FIELD_LENGTH);
    return;
  }

  field.append(data, endPoint);
  header = HEADER_FIELD;
}

void RequestDecoder::HandleHeaderValue(const char *data, size_t length) {
  std::string headerWaitString = GetWaitString();

  // http attack
  if ((value.size() + headerWaitString.size() + length) > MAX_HTTP_FIELD_LENGTH) {
    UpdateError(HTTP_INVALID_VALUE_LENGTH);
    return;
  }

  value.append(headerWaitString);
  value.append(data, length);
  header = HEADER_VALUE;
}

int RequestDecoder::HandleHeadersComplete() {
  // CHECK_NOTNULL(request);

  // Add final header.
  if (!field.empty()) {
    request->headers[field] = value;
  }
  field.clear();
  value.clear();

  request->method = GetMethodString();
  request->keepAlive = GetKeepAlive();
  size_t schemeIndex = url.find("://");
  bool domainDecode = (schemeIndex != std::string::npos);
  Try<http::URL> httpUrl = http::URL::Decode(url, domainDecode);
  url.clear();
  if (httpUrl.IsError()) {
    return http_parsing::FAILURE;
  }
  request->url = httpUrl.Get();

  return http_parsing::SUCCESS;
}

void RequestDecoder::HandleBody(const char *data, size_t length) {
  std::string bodyWaitString = GetWaitString();

  // http attack
  if ((request->body.size() + bodyWaitString.size() + length) > MAX_HTTP_BODY_LENGTH) {
    // BUS_LOG(INFO) << "Request body is too large !";
    failure = true;
    return;
  }

  request->body.append(bodyWaitString);
  request->body.append(data, length);
}

int RequestDecoder::HandleMessageComplete() {
  if (failure) {
    delete request;
    request = nullptr;
  } else {
    requests.push_back(request);
    request = nullptr;
  }

  return http_parsing::SUCCESS;
}

}  // namespace mindspore
