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

#include "udp/udpmgr.h"
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <atomic>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <memory>
#include <csignal>
#include "securec/include/securec.h"
#include "actor/aid.h"
#include "actor/log.h"
#include "actor/msg.h"
#include "tcp/tcpmgr.h"
#include "udp/udp_adapter.h"

namespace mindspore {

IOMgr::MsgHandler g_udpMsgHandler;

namespace udpmgr {
static std::string g_udpAdvertiseUrl = "";
}

std::recursive_mutex UDPMgr::sendRecordMutex; /* Protect _sendRecord */
std::map<std::string, CircleArray<UdpRecord> *> UDPMgr::sendRecord;
int UDPMgr::sendRules;

std::recursive_mutex UDPMgr::recvRecordMutex; /* Protect _recvRecord */
std::map<std::string, CircleArray<UdpRecord> *> UDPMgr::recvRecord;
int UDPMgr::recvRules;

int UdpUtil::SetSocket(int fd) {
  int optionVal = 1;
  int ret;

  ret = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<char *>(&optionVal), sizeof(optionVal));
  if (ret) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "setsockopt SO_REUSEADDR fail
    //    ,%s",
    //                        "fd:%d,err:%d", fd, errno);
    return -1;
  }

  return 0;
}

int UdpUtil::CreateSocket(sa_family_t family) {
  int ret;
  int fd;

  // create server socket
  fd = ::socket(family, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "create socket fail:%s",
    //    "err:%d",
    //                        errno);
    return -1;
  }

  ret = SetSocket(fd);
  if (ret < 0) {
    close(fd);
    return -1;
  }

  return fd;
}

void UdpUtil::RecordSendUdpPkg(std::map<std::string, CircleArray<UdpRecord> *> aSendRecord, int sendRules,
                               const std::string &peer, size_t size, int ret) {
  if (sendRules <= 0) {
    return;
  }
  RecordUdpPkg(aSendRecord, peer, size, ret);
}

void UdpUtil::RecordRecvUdpPkg(std::map<std::string, CircleArray<UdpRecord> *> aRecvRecord, int recvRules,
                               const std::string &peer, size_t size, int ret) {
  if (recvRules <= 0) {
    return;
  }
  RecordUdpPkg(aRecvRecord, peer, size, ret);
}

void UdpUtil::RecordUdpPkg(std::map<std::string, CircleArray<UdpRecord> *> recordMap, const std::string &peer,
                           size_t size, int ret) {
  if (recordMap.find(peer) != recordMap.end()) {
    CircleArray<UdpRecord> *record = recordMap[peer];
    if (record == nullptr) {
      return;
    }
    UdpRecord *element = record->nextElement();
    if (element == nullptr) {
      return;
    }

    element->pktLength = size;
    element->ret = ret;
    element->when = std::chrono::steady_clock::now();
  }
}

void UdpUtil::logRecordUdp(const UdpRecord *record) {
  // std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  // ICTSBASE_LOG_STRING(
  // ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "UDP pkg:pktlen,ret,b,%s", "p=%zd,r=%d,b=%llu ms",
  //  record->pktLength, record->ret,
  //  (unsigned long long)(std::chrono::duration_cast<std::chrono::milliseconds>(now - record->when).count()));
}

bool UdpUtil::WriteMsgMagicID(MsgHeader *header, const unsigned int headerLen) {
  errno_t ret;
  ret = memcpy_s(header, headerLen, MINDRT_MAGICID, sizeof(MINDRT_MAGICID) - 1);
  if (ret != EOK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "copy magic to buf failed,errno,magic:%s", "err:%d,m:%s", ret, BUS_MAGICID.c_str());
    return false;
  }
  return true;
}

bool UdpUtil::WriteMsgHeader(char *cur, const unsigned int curLen, MsgHeader *header,
                             const std::unique_ptr<MessageBase> &msg, const std::string &to, const std::string &from) {
  errno_t ret;
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                      "nameLen:,token:,fromLen:,bodyLen:%s", "%zd,%zd,%zd,%zd", msg->name.size(), to.size(),
  //                      from.size(), msg->body.size());

  header->nameLen = htonl(static_cast<uint32_t>(msg->name.size()));
  header->token = htonl(static_cast<uint32_t>(to.size()));
  header->fromLen = htonl(static_cast<uint32_t>(from.size()));
  header->bodyLen = htonl(static_cast<uint32_t>(msg->body.size()));

  ret = memcpy_s(cur, MAX_UDP_LEN, header, sizeof(MsgHeader));
  if (ret != EOK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "copy MsgHeader to buf failed,errno,size(msgheader):%s", "err:%d,s:%zd", ret,
    //                        sizeof(MsgHeader));
    return false;
  }
  return true;
}

bool UdpUtil::WriteMsgName(char *cur, const unsigned int curLen, const std::unique_ptr<MessageBase> &msg) {
  errno_t ret;
  ret = memcpy_s(cur, curLen, msg->name.data(), msg->name.size());
  if (ret != EOK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "copy name to buf failed,errno,name:%s", "err:%d,n:%s", ret, msg->name.c_str());
    return false;
  }
  return true;
}

bool UdpUtil::WriteMsgTo(char *cur, const unsigned int curLen, const std::string &to) {
  errno_t ret;
  ret = memcpy_s(cur, curLen, to.data(), to.size());
  if (ret != EOK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "copy TO to buf failed,errno,to:%s", "err:%d,to:%s", ret, to.c_str());
    return false;
  }
  return true;
}

bool UdpUtil::WriteMsgFrom(char *cur, const unsigned int curLen, const std::string &from) {
  errno_t ret;
  ret = memcpy_s(cur, curLen, from.data(), from.size());
  if (ret != EOK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "copy from to buf failed,errno,from:%s", "err:%d,f:%s", ret, from.c_str());
    return false;
  }
  return true;
}

bool UdpUtil::WriteMsgBody(char *cur, const unsigned int curLen, const std::unique_ptr<MessageBase> &msg) {
  if (msg->body.size() > 0) {
    errno_t ret;
    ret = memcpy_s(cur, curLen, msg->body.data(), msg->body.size());
    if (ret != EOK) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                          "copy body to buf failed,errno,body size:%s", "err:%d,sz:%zd", ret, msg->body.size());
      return false;
    }
  }
  return true;
}

// write message to the buffer
bool UdpUtil::WriteMsgToBuf(char *buf, const unsigned int bufLen, const std::unique_ptr<MessageBase> &msg,
                            const std::string &to, const std::string &from) {
  if (buf == nullptr) {
    return false;
  }
  char *cur = buf;
  unsigned int curLen = bufLen;
  MsgHeader header;
  State state = State::MAGICID;

  // run state machine
  switch (state) {
    case State::MAGICID:
      if (!WriteMsgMagicID(&header, sizeof(header))) {
        return false;
      }
      // state = State::MSG_HEADER;
    /* fall through */
    case State::MSG_HEADER:
      if (!WriteMsgHeader(cur, bufLen, &header, msg, to, from)) {
        return false;
      }
      cur = cur + sizeof(MsgHeader);
      curLen = bufLen - sizeof(MsgHeader);
      // state = State::NAME;
    /* fall through */
    case State::NAME:
      if (!WriteMsgName(cur, curLen, msg)) {
        return false;
      }
      cur = cur + msg->name.size();
      curLen = curLen - msg->name.size();
      // state = State::TO;
    /* fall through */
    case State::TO:
      if (!WriteMsgTo(cur, curLen, to)) {
        return false;
      }
      cur = cur + to.size();
      curLen = curLen - to.size();
      // state = State::FROM;
    /* fall through */
    case State::FROM:
      if (!WriteMsgFrom(cur, curLen, from)) {
        return false;
      }
      cur = cur + from.size();
      curLen = curLen - from.size();
      // state = State::BODY;
    /* fall through */
    default:
      if (!WriteMsgBody(cur, curLen, msg)) {
        return false;
      }
  }  // end switch

  return true;
}

bool UdpUtil::ParseMsgHeader(const uint32_t &remainingLen, char *cur, MsgHeader **headerPtr) {
  if (remainingLen < sizeof(MsgHeader)) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "remainingLen(r),sizeof MsgHeader(s),state(t):%s", "r:%u,s:%zd,t:%u", remainingLen,
    //                        sizeof(MsgHeader), MSG_HEADER);
    return false;
  }
  *headerPtr = reinterpret_cast<MsgHeader *>(cur);
  if (*headerPtr == nullptr) {
    return false;
  }
  MsgHeader *header = *headerPtr;
  EvbufMgr::HeaderNtoH(header);
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                      "recv nameLen(nl),token(tl),fromLen(fl),bodyLen(bl):%s", "nl:%u,tl:%u,fl:%u,bl:%u",
  //                      header->nameLen, header->token, header->fromLen, header->bodyLen);
  uint32_t payloadLen = remainingLen - sizeof(MsgHeader);
  if (payloadLen != (header->nameLen + header->token + header->fromLen + header->bodyLen)) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                        "check msg len fail,remainingLen:(r),nameLen(nl),token(tl),fromLen(fl),bodyLen(bl):%s",
    //                        "r:%u,nl:%u,tl:%u,fl:%u,bl:%u", payloadLen, header->nameLen, header->token,
    //                        header->fromLen, header->bodyLen);
    return false;
  }
  return true;
}

std::unique_ptr<MessageBase> UdpUtil::ParseMsg(char *buf, uint32_t bufLen) {
  char *cur = buf;
  State state;
  uint32_t remainingLen;
  std::unique_ptr<MessageBase> msg(new (std::nothrow) MessageBase());
  // BUS_OOM_EXIT(msg);

  remainingLen = bufLen;
  state = MSG_HEADER;
  MsgHeader *header = nullptr;

  switch (state) {
    case MSG_HEADER:
      if (!ParseMsgHeader(remainingLen, cur, &header)) {
        return nullptr;
      }
      cur = cur + sizeof(MsgHeader);
      remainingLen = remainingLen - sizeof(MsgHeader);
      // state = NAME;
    /* fall through */
    case NAME:
      msg->name = std::string(cur, header->nameLen);
      cur = cur + header->nameLen;
      remainingLen = remainingLen - header->nameLen;
      // state = TO;
    /* fall through */
    case TO:
      msg->to = AID(std::string(cur, header->token));
      cur = cur + header->token;
      remainingLen = remainingLen - header->token;
      // state = FROM;
    /* fall through */
    case FROM:
      msg->from = AID(std::string(cur, header->fromLen));
      cur = cur + header->fromLen;
      remainingLen = remainingLen - header->fromLen;
      // state = BODY;
    /* fall through */
    default:
      msg->body = std::string(cur, header->bodyLen);
  }

  return msg;
}

UDPMgr::~UDPMgr() {
  try {
    FinishDestruct();
  } catch (...) {
  }
}

void UDPMgr::RegisterMsgHandle(MsgHandler handler) { g_udpMsgHandler = handler; }

bool UDPMgr::Init() {
  do {
    sendBuf = new (std::nothrow) char[MAX_UDP_LEN];
    if (sendBuf == nullptr) {
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new sendBuf failed");
      break;
    }
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(sendBuf, MAX_UDP_LEN, 0, MAX_UDP_LEN);

    recvBuf = new (std::nothrow) char[MAX_UDP_LEN];
    if (recvBuf == nullptr) {
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new recvBuf failed");
      break;
    }
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(recvBuf, MAX_UDP_LEN, 0, MAX_UDP_LEN);

    evloop = new (std::nothrow) EvLoop();
    if (evloop == nullptr) {
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new EvLoop failed");
      break;
    }

    bool ok = evloop->Init(UDP_EVLOOP_THREADNAME);
    if (!ok) {
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "EvLoop init failed");
      break;
    }
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "init succ");
    return true;
  } while (false);

  if (recvBuf != nullptr) {
    delete[] recvBuf;
    recvBuf = nullptr;
  }
  if (sendBuf != nullptr) {
    delete[] sendBuf;
    sendBuf = nullptr;
  }
  if (evloop != nullptr) {
    delete evloop;
    evloop = nullptr;
  }
  serverFd = -1;
  return false;
}

void UDPMgr::RecvMsg(int server, uint32_t events, void *arg) {
  char *buf = reinterpret_cast<char *>(arg);
  struct sockaddr_in fromAddr;
  socklen_t fromLen = sizeof(fromAddr);

  //  ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "events:%u,server:%d", events, server);
  // check magic
  if (buf == nullptr) {
    return;
  }

  ssize_t count = 0;
  count = recvfrom(server, buf, MAX_UDP_LEN, 0, (struct sockaddr *)&fromAddr, &fromLen);
  if (-1 == count) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "recv
    //    failed,return,errno:%s",
    //                        "r:%s,e:%d", std::to_string(count).c_str(), errno);
    return;
  }
  char IPdotdec[IP_STR_LENGTH];
  inet_ntop(AF_INET, reinterpret_cast<void *>(&(fromAddr.sin_addr)), IPdotdec, IP_STR_LENGTH);

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "recv udp packet]%s",
  //                      "count:%s,ip:%s,port:%s", std::to_string(count).c_str(), IPdotdec,
  //                      std::to_string(ntohs(fromAddr.sin_port)).c_str());

  std::unique_ptr<MessageBase> msg;

  ssize_t magicSize = sizeof(MINDRT_MAGICID) - 1;
  if (count > magicSize && 0 == strncmp(buf, MINDRT_MAGICID, magicSize)) {
    msg = UdpUtil::ParseMsg(buf, count);
  } else {
    msg = Parse3rdMsg(buf, count);
  }

  if (msg == nullptr) {
    return;
  }

  bool validAid = msg->from.OK() && msg->to.OK();
  if (!validAid) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "from/to is invalid]%s",
    //                        "from:%s,to:%s", std::string(msg->from).c_str(), std::string(msg->to).c_str());
    return;
  }

  // change message type from KMSG to KUDP
  msg->type = MessageBase::Type::KUDP;

  recvRecordMutex.lock();
  UdpUtil::RecordRecvUdpPkg(recvRecord, recvRules, msg->from.UnfixUrl(), msg->body.size(), count);
  recvRecordMutex.unlock();

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "message]%s",
  //                      "name:%s,from:%s,to:%s", msg->name.c_str(), std::string(msg->from).c_str(),
  //                      std::string(msg->to).c_str());

  if (g_udpMsgHandler != nullptr) {
    g_udpMsgHandler(std::move(msg));
  } else {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "g_udpMsgHandler was not found");
  }
}

bool UDPMgr::StartIOServer(const std::string &url, const std::string &advertiseUrl) {
  IOSockaddr addr;
  url_ = url;
  udpmgr::g_udpAdvertiseUrl = advertiseUrl;

  if (udpmgr::g_udpAdvertiseUrl.empty()) {
    udpmgr::g_udpAdvertiseUrl = url_;
  }
  if (!SocketOperate::GetSockAddr(url_, addr)) {
    return false;
  }

  // create server socket
  serverFd = UdpUtil::CreateSocket(addr.sa.sa_family);
  if (serverFd < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "create socket fail,errno,url,advertiseUrl:%s", "e:%d,u:%s,s:%s", errno, url_.c_str(),
    //                        g_udpAdvertiseUrl.c_str());
    return false;
  }

  // bind
  if (::bind(serverFd, (struct sockaddr *)&addr, sizeof(IOSockaddr))) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "bind fail,errno,url,advertiseUrl:%s", "e:%d,u:%s,s:%s", errno, url_.c_str(),
    //                        g_udpAdvertiseUrl.c_str());
    return false;
  }

  // register read event callback for server socket
  int retval = evloop->AddFdEvent(serverFd, EPOLLIN, RecvMsg, reinterpret_cast<void *>(recvBuf));
  if (retval != MINDRT_OK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "add event
    //    failed,url,serverFd:%s",
    //                        "u:%s,s:%d", url_.c_str(), serverFd);
    return false;
  }
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
  //                      "start server succ,url,advertiseUrl:%s", "u:%s,au:%s", url_.c_str(),
  //                      g_udpAdvertiseUrl.c_str());

  return true;
}

int UDPMgr::Send(std::unique_ptr<MessageBase> &&msg, bool remoteLink, bool isExactNotRemote) {
  IOSockaddr toAddr;
  std::string from = msg->from.Name() + "@" + udpmgr::g_udpAdvertiseUrl;
  std::string to = msg->to;

  size_t sendLen = sizeof(MsgHeader) + std::string(msg->name).size() + to.size() + from.size() + msg->body.size();

  if (sendLen > MAX_UDP_LEN) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "sendlen,maxsendlen,name,from,to,bodysize:%s", "sl:%zd,maxsl:%d,n:%s,f:%s,to:%s,sz:%zd",
    //                        sendLen, MAX_UDP_LEN, msg->name.c_str(), from.c_str(), to.c_str(), msg->body.size());
    return UDP_MSG_TOO_BIG;
  }

  if (!SocketOperate::GetSockAddr(to, toAddr)) {
    return UDP_MSG_ADDR_ERR;
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "send msg:%s",
  //                      "name:%s,f:%s,to:%s,sz:%zd", msg->name.c_str(), from.c_str(), to.c_str(), sendLen);

  std::lock_guard<std::mutex> lock(sendMutex);

  bool ok = UdpUtil::WriteMsgToBuf(reinterpret_cast<char *>(sendBuf), MAX_UDP_LEN, msg, to, from);
  if (!ok) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "WriteMsgToBuf fail,from,to,len:%s", "f:%s,t:%s,l:%zd", from.c_str(), to.c_str(),
    //                        sendLen);
    return UDP_MSG_WRITE_ERR;
  }

  int sendRet = 0;
  int ret = sendto(serverFd, sendBuf, sendLen, 0, (struct sockaddr *)&toAddr, sizeof(toAddr));
  if (ret < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "sendto
    //    fail,errno,from,to,len:%s",
    //                        "e:%d,f:%s,t:%s,s:%zd", errno, from.c_str(), to.c_str(), sendLen);
    sendRet = UDP_MSG_SEND_ERR;
  } else {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "sendto succ,from,to,len:%s",
    //                        "f:%s,t:%s,l:%zd", from.c_str(), to.c_str(), sendLen);
    sendRet = UDP_MSG_SEND_SUCCESS;
  }
  UDPMgr::sendRecordMutex.lock();
  UdpUtil::RecordSendUdpPkg(sendRecord, sendRules, msg->to.UnfixUrl(), msg->body.size(), ret);
  UDPMgr::sendRecordMutex.unlock();
  return sendRet;
}

void UDPMgr::Link(const AID &sAid, const AID &dAid) {
  // do nothing
}

void UDPMgr::UnLink(const AID &dAid) {
  // do nothing
}

void UDPMgr::Reconnect(const AID &sAid, const AID &dAid) {
  // do nothing
}

void UDPMgr::Finish() {
  if (evloop != nullptr) {
    evloop->Finish();
    delete evloop;
    evloop = nullptr;
  }

  if (recvBuf != nullptr) {
    delete[] recvBuf;
    recvBuf = nullptr;
  }
  if (sendBuf != nullptr) {
    delete[] sendBuf;
    sendBuf = nullptr;
  }
  if (serverFd > 0) {
    close(serverFd);
    serverFd = -1;
  }
}

void UDPMgr::FinishDestruct() { Finish(); }

uint64_t UDPMgr::GetOutBufSize() { return 1; }
uint64_t UDPMgr::GetInBufSize() { return 1; }

int UDPMgr::AddRuleUdp(std::string peer, int recordNum) {
  CircleArray<UdpRecord> *record = nullptr;

  if (recordNum > 0) {
    sendRecordMutex.lock();
    if (sendRecord.find(peer) != sendRecord.end()) {
      sendRecordMutex.unlock();
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "peer already exist,%s",
      //      "p:%s",
      //                          peer.c_str());
      return UDPErrorCode::FAIL_RULE_CONFLICT;
    }
    record = new (std::nothrow) CircleArray<UdpRecord>(recordNum);
    if (record == nullptr) {
      sendRecordMutex.unlock();
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "record is null!");
      return UDPErrorCode::FAIL_OOM;
    }
    sendRecord[peer] = record;

    ++sendRules;
    sendRecordMutex.unlock();

    recvRecordMutex.lock();
    record = new (std::nothrow) CircleArray<UdpRecord>(recordNum);
    if (record == nullptr) {
      /* It is necessary to record sending and receiving information at the
         same time otherwise it does not make sense */
      sendRecordMutex.lock();
      delete sendRecord[peer];
      sendRecord.erase(peer);
      --sendRules;
      sendRecordMutex.unlock();
      recvRecordMutex.unlock();
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "record is null!");
      return UDPErrorCode::FAIL_OOM;
    }
    recvRecord[peer] = record;
    ++recvRules;
    recvRecordMutex.unlock();
  }

  return UDPErrorCode::SUCCESS_RTN;
}

void UDPMgr::DelRuleUdp(std::string peer, bool outputLog) {
  CircleArray<UdpRecord> *record = nullptr;

  sendRecordMutex.lock();
  if (sendRecord.find(peer) != sendRecord.end()) {
    record = sendRecord[peer];
    sendRecord.erase(peer);
    --sendRules;
    if (record != nullptr) {
      if (outputLog) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "sent to udp peer
        //        ip:%s",
        //                            "v:%s", peer.c_str());
        record->traverseElements(UdpUtil::logRecordUdp);
      }
      delete record;
    }
  }
  sendRecordMutex.unlock();

  recvRecordMutex.lock();
  if (recvRecord.find(peer) != recvRecord.end()) {
    record = recvRecord[peer];
    recvRecord.erase(peer);
    --recvRules;
    if (record != nullptr) {
      if (outputLog) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Recvfrom udp peer
        //        ip:%s",
        //                            "v:%s", peer.c_str());
        record->traverseElements(UdpUtil::logRecordUdp);
      }
      delete record;
    }
  }
  recvRecordMutex.unlock();
}

}  // namespace mindspore
