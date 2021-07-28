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

#include "udp/udp_adapter.h"
#include <arpa/inet.h>
#include <string>
#include <memory>
#include "actor/aid.h"
#include "actor/log.h"
#include "actor/msg.h"

namespace mindspore {
#define UC_MSG_HEADER_OFFSET sizeof(struct UCHeader)

// size of hpuc_mbuf_s
constexpr size_t UC_MSG_MBUF_OFFSET = 48;

constexpr uint32_t PACKET_FLAG = 0x1213F4F5;

bool CheckUdpPacket(const void *ucMsg, const uint32_t count, struct UCHeader *header) {
  // don't check if the parameters are nullptr, because the caller will guarantee
  bool fPacket = ((header->packetFlag) != PACKET_FLAG);
  if (fPacket) {
    return false;
  }

  void *udpData = reinterpret_cast<void *>(header);
  bool fName =
    (header->msgNameLen >= count) ||
    ((reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET + header->msgNameLen) <=
     reinterpret_cast<const char *>(ucMsg)) ||
    ((reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET) >= (reinterpret_cast<const char *>(ucMsg) + count));
  if (fName) {
    return false;
  }

  bool fFrom = (header->srcPidLen >= count) ||
               ((reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET + header->msgNameLen + header->srcPidLen) <=
                reinterpret_cast<const char *>(ucMsg)) ||
               ((reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET + header->msgNameLen) >=
                (reinterpret_cast<const char *>(ucMsg) + count));
  if (fFrom) {
    return false;
  }

  bool fTo = (header->destPidLen >= count) ||
             ((reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET + header->msgNameLen + header->srcPidLen +
               header->destPidLen) <= reinterpret_cast<const char *>(ucMsg)) ||
             ((reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET + header->msgNameLen + header->srcPidLen) >=
              (reinterpret_cast<const char *>(ucMsg) + count));

  if (fTo) {
    return false;
  }

  return true;
}

std::unique_ptr<MessageBase> Parse3rdMsg(const char *buf, uint32_t bufLen) {
  std::unique_ptr<MessageBase> msg(new (std::nothrow) MessageBase());
  // BUS_OOM_EXIT(msg);
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "parse msg, bufLen:,minLen:%s",
  //                      "%u,%zd", bufLen, sizeof(struct UCHeader));

  if (bufLen < UC_MSG_MBUF_OFFSET + sizeof(struct UCHeader)) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "parse msg, bufLen < :bufLen,maxLen:%s", "%u,%zd", bufLen,
    //                        UC_MSG_MBUF_OFFSET + sizeof(struct UCHeader));
    return nullptr;
  }
  // size of hpuc_mbuf_s
  void *udpData = const_cast<char *>(buf) + UC_MSG_MBUF_OFFSET;

  auto *header = (struct UCHeader *)udpData;

  // check the validity of the receiving packet, in case that core dump in the
  // string constructor if the second parameter >= 256*1024.
  if (!CheckUdpPacket(const_cast<char *>(buf), bufLen, header)) {
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "recv invalid packet, will drop it,len=%u", bufLen);
    return nullptr;
  }

  char *cur = reinterpret_cast<char *>(udpData) + UC_MSG_HEADER_OFFSET;
  if (header->msgNameLen > strlen(cur)) {
    return nullptr;
  }
  msg->name = std::string(cur, header->msgNameLen);

  cur = cur + header->msgNameLen;

  char srcIPdotdec[IP_STR_LENGTH];
  inet_ntop(AF_INET, reinterpret_cast<void *>(&header->srcIP), srcIPdotdec, IP_SIZE);
  if (header->srcPidLen > strlen(cur)) {
    return nullptr;
  }
  msg->from =
    AID(std::string(cur, header->srcPidLen) + "@udp://" + srcIPdotdec + ":" + std::to_string(header->srcPort));

  cur = cur + header->srcPidLen;
  char destIPdotdec[IP_STR_LENGTH];
  inet_ntop(AF_INET, reinterpret_cast<void *>(&header->destIP), destIPdotdec, IP_SIZE);
  if (header->destPidLen > strlen(cur)) {
    return nullptr;
  }
  msg->to =
    AID(std::string(cur, header->destPidLen) + "@udp://" + srcIPdotdec + ":" + std::to_string(header->destPort));

  cur = cur + header->destPidLen;
  if ((header->dataSize > 0) && (header->dataSize < MAX_UDP_LEN)) {
    msg->body = std::string(cur, header->dataSize);
  }

  return msg;
}

}  // namespace mindspore
