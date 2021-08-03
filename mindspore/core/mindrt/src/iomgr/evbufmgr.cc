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

#include "iomgr/evbufmgr.h"
#include <unistd.h>
#include <arpa/inet.h>
#include <memory>
#include <string>
#include "actor/log.h"
#include "actor/msg.h"
#include "utils/os_utils.h"
#include "securec/include/securec.h"

namespace mindspore {

namespace event {
static std::string g_advertiseAddr;
}

void EvbufMgr::HeaderNtoH(MsgHeader *header) {
  header->nameLen = ntohl(header->nameLen);
  header->token = ntohl(header->token);
  header->fromLen = ntohl(header->fromLen);
  header->bodyLen = ntohl(header->bodyLen);
}

// write message to the buffer
void EvbufMgr::PrepareRecvMsg(Connection *conn) {
  size_t recvNameLen = static_cast<size_t>(conn->recvHeader.nameLen);
  size_t recvToLen = static_cast<size_t>(conn->recvHeader.token);
  size_t recvFromLen = static_cast<size_t>(conn->recvHeader.fromLen);
  size_t recvBodyLen = static_cast<size_t>(conn->recvHeader.bodyLen);
  if (recvNameLen > MAX_KMSG_NAME_LEN || recvToLen > MAX_KMSG_TO_LEN || recvFromLen > MAX_KMSG_FROM_LEN ||
      recvBodyLen > MAX_KMSG_BODY_LEN) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Drop invalid tcp data.");
    conn->connState = ConnectionState::DISCONNECTING;
    return;
  }

  int i = 0;
  MessageBase *msg = new (std::nothrow) MessageBase();
  //  BUS_OOM_EXIT(msg);

  msg->name.resize(recvNameLen);
  conn->recvTo.resize(recvToLen);
  conn->recvFrom.resize(recvFromLen);
  msg->body.resize(recvBodyLen);

  conn->recvIov[i].iov_base = const_cast<char *>(msg->name.data());
  conn->recvIov[i].iov_len = msg->name.size();
  ++i;
  conn->recvIov[i].iov_base = const_cast<char *>(conn->recvTo.data());
  conn->recvIov[i].iov_len = conn->recvTo.size();
  ++i;
  conn->recvIov[i].iov_base = const_cast<char *>(conn->recvFrom.data());
  conn->recvIov[i].iov_len = conn->recvFrom.size();
  ++i;
  conn->recvIov[i].iov_base = const_cast<char *>(msg->body.data());
  conn->recvIov[i].iov_len = msg->body.size();
  ++i;

  conn->recvMsg.msg_iov = conn->recvIov;
  conn->recvMsg.msg_iovlen = i;
  conn->recvTotalLen = msg->name.size() + conn->recvTo.size() + conn->recvFrom.size() + msg->body.size();
  conn->recvMsgBase = msg;
}

void SetAdvertiseAddr(const std::string &advertiseUrl) {
  size_t index = advertiseUrl.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index == std::string::npos) {
    event::g_advertiseAddr = advertiseUrl;
  } else {
    event::g_advertiseAddr = advertiseUrl.substr(index + sizeof(URL_PROTOCOL_IP_SEPARATOR) - 1);
  }
}

std::string EncodeHttpMsg(MessageBase *msg) {
  static const std::string postLineBegin = std::string() + "POST /";
  static const std::string postLineEnd = std::string() + " HTTP/1.1\r\n";

  static const std::string userAgentLineBegin = std::string() + "User-Agent: libprocess/";

  static const std::string fromLineBegin = std::string() + "Libprocess-From: ";

  static const std::string connectLine = std::string() + "Connection: Keep-Alive\r\n";

  static const std::string hostLine = std::string() + "Host: \r\n";

  static const std::string chunkedBeginLine = std::string() + "Transfer-Encoding: chunked\r\n\r\n";
  static const std::string chunkedEndLine = std::string() + "\r\n" + "0\r\n" + "\r\n";
  static const std::string commonEndLine = std::string() + "\r\n";

  std::string postLine;
  if (msg->To().Name() != "") {
    postLine = postLineBegin + msg->To().Name() + "/" + msg->Name() + postLineEnd;
  } else {
    postLine = postLineBegin + msg->Name() + postLineEnd;
  }

  std::string userAgentLine = userAgentLineBegin + msg->From().Name() + "@" + event::g_advertiseAddr + commonEndLine;

  std::string fromLine = fromLineBegin + msg->From().Name() + "@" + event::g_advertiseAddr + commonEndLine;

  if (msg->Body().size() > 0) {
    std::ostringstream bodyLine;
    bodyLine << std::hex << msg->Body().size() << "\r\n";
    bodyLine.write(msg->Body().data(), msg->Body().size());
    return postLine + userAgentLine + fromLine + connectLine + hostLine + chunkedBeginLine + bodyLine.str() +
           chunkedEndLine;
  }

  return postLine + userAgentLine + fromLine + connectLine + hostLine + commonEndLine;
}

// write message to the buffer
void EvbufMgr::PrepareSendMsg(Connection *conn, MessageBase *msg, const std::string &advertiseUrl, bool isHttpKmsg) {
  int i = 0;
  if (msg->type == MessageBase::Type::KMSG) {
    if (!isHttpKmsg) {
      conn->sendTo = msg->to;
      conn->sendFrom = msg->from.Name() + "@" + advertiseUrl;

      conn->sendHeader.nameLen = htonl(static_cast<uint32_t>(msg->name.size()));
      conn->sendHeader.token = htonl(static_cast<uint32_t>(conn->sendTo.size()));
      conn->sendHeader.fromLen = htonl(static_cast<uint32_t>(conn->sendFrom.size()));
      conn->sendHeader.bodyLen = htonl(static_cast<uint32_t>(msg->body.size()));

      conn->sendIov[i].iov_base = &conn->sendHeader;
      conn->sendIov[i++].iov_len = sizeof(conn->sendHeader);

      conn->sendIov[i].iov_base = const_cast<char *>(msg->name.data());
      conn->sendIov[i++].iov_len = msg->name.size();

      conn->sendIov[i].iov_base = const_cast<char *>(conn->sendTo.data());
      conn->sendIov[i++].iov_len = conn->sendTo.size();

      conn->sendIov[i].iov_base = const_cast<char *>(conn->sendFrom.data());
      conn->sendIov[i++].iov_len = conn->sendFrom.size();

      conn->sendIov[i].iov_base = const_cast<char *>(msg->body.data());
      conn->sendIov[i++].iov_len = msg->body.size();

      conn->sendMsg.msg_iov = conn->sendIov;
      conn->sendMsg.msg_iovlen = i;
      conn->sendTotalLen =
        sizeof(conn->sendHeader) + msg->name.size() + conn->sendTo.size() + conn->sendFrom.size() + msg->body.size();
      conn->sendMsgBase = msg;

      // update metrics
      conn->sendMetrics->UpdateMax(msg->body.size());
      conn->sendMetrics->UpdateName(msg->name);

      return;
    } else {
      if (event::g_advertiseAddr.empty()) {
        SetAdvertiseAddr(advertiseUrl);
      }

      msg->body = EncodeHttpMsg(msg);
    }
  }

  conn->sendIov[i].iov_base = const_cast<char *>(msg->body.data());
  conn->sendIov[i++].iov_len = msg->body.size();

  conn->sendMsg.msg_iov = conn->sendIov;
  conn->sendMsg.msg_iovlen = i;
  conn->sendTotalLen = msg->body.size();
  conn->sendMsgBase = msg;

  // update metrics
  conn->sendMetrics->UpdateMax(msg->body.size());
  conn->sendMetrics->UpdateName(msg->name);
}

}  // namespace mindspore
