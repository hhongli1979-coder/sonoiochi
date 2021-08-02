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

#include "iomgr/linkmgr.h"
#include <netinet/tcp.h>
#include <sys/eventfd.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <atomic>
#include <mutex>
#include <queue>
#include <memory>
#include <utility>
#include <string>
#include <thread>
#include <csignal>
#include "securec/include/securec.h"
#include "actor/log.h"
#include "iomgr/evbufmgr.h"
#include "actor/aid.h"
#include "actor/msg.h"
#include "tcp/tcp_socket.h"
#ifdef SSL_ENABLED
#include "ssl/openssl_wrapper.h"
#include "ssl/ssl_socket.h"
#endif
#ifdef HTTP_ENABLED
#include "httpd/http_parser.h"
#endif

namespace mindspore {
LinkMgr *LinkMgr::linkMgr = nullptr;
std::mutex LinkMgr::linkMutex;

void LinkMgr::SetLinkPattern(bool linkPattern) { doubleLink = linkPattern; }

void LinkMgr::CloseConnection(Connection *conn) {
  if (conn == nullptr) {
    return;
  }

  if (conn->recvEvloop != nullptr) {
    conn->recvEvloop->DelFdEvent(conn->fd);
  }

  // trigger Exit message note that this should be called before erasing link. Because we may chang isExited flag
  // by to in this fun. And if isExited has been set to true, it means Exit message has been send before, do nothing.
  if (!conn->isExited) {
    DeleteLinker(conn->to, conn->fd);
  }

  if (conn->recvMsgBase != nullptr) {
    delete conn->recvMsgBase;
  }

  DelRemoteLink(conn);

  // erase link
  if (!conn->to.empty()) {
    if (conn->isRemote) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "remove remote link]%s",
      //      "to:%s",
      //                          conn->to.c_str());
      remoteLinks.erase(conn->to);
    } else {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "remove local link]%s",
      //      "to:%s",
      //                          conn->to.c_str());
      links.erase(conn->to);
    }
  }

  if (conn->sendTotalLen != 0 && conn->sendMsgBase != nullptr) {
    delete conn->sendMsgBase;
  }
  MessageBase *tmpmsg = nullptr;
  while (!conn->sendQueue.empty()) {
    tmpmsg = conn->sendQueue.front();
    conn->sendQueue.pop();
    delete tmpmsg;
  }
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "close connection]%s",
  //                      "fd:%d,from:%s,to:%s,isRemote:%d,free send msg num:%u", conn->fd, conn->from.c_str(),
  //                      conn->to.c_str(), conn->isRemote, freeMsgNum);

  if (conn->socketOperate != nullptr) {
    conn->socketOperate->Close(conn);
    delete conn->socketOperate;
  }

  if (conn->sendMetrics != nullptr) {
    delete conn->sendMetrics;
  }

  delete conn;
}

Connection *LinkMgr::FindLink(const std::string &to, bool remoteLink) {
  Connection *conn = nullptr;
  if (!remoteLink) {
    auto iter = links.find(to);
    if (iter != links.end()) {
      conn = iter->second;
      return conn;
    }
  }
  auto iter = remoteLinks.find(to);
  if (iter != remoteLinks.end()) {
    conn = iter->second;
  }

  return conn;
}
Connection *LinkMgr::ExactFindLink(const std::string &to, bool remoteLink) {
  Connection *conn = nullptr;
  if (!remoteLink) {
    auto iter = links.find(to);
    if (iter != links.end()) {
      conn = iter->second;
    }
  } else {
    auto iter = remoteLinks.find(to);
    if (iter != remoteLinks.end()) {
      conn = iter->second;
    }
  }
  return conn;
}

Connection *LinkMgr::FindLink(const std::string &to, bool remoteLink, bool exactNotRemote) {
  if (exactNotRemote) {
    return ExactFindLink(to, false);
  } else {
    return FindLink(to, remoteLink);
  }
}

void LinkMgr::RefreshMetrics() {
  for (const auto &iter : links) {
    iter.second->sendMetrics->Refresh();
  }
  for (const auto &iter : remoteLinks) {
    iter.second->sendMetrics->Refresh();
  }
}

Connection *LinkMgr::FindMaxLink() {
  Connection *conn = nullptr;
  int count = 0;
  for (const auto &iter : links) {
    if (iter.second->sendMetrics->sendSum > count) {
      count = iter.second->sendMetrics->sendSum;
      conn = iter.second;
    }
  }
  for (const auto &iter : remoteLinks) {
    if (iter.second->sendMetrics->sendSum > count) {
      count = iter.second->sendMetrics->sendSum;
      conn = iter.second;
    }
  }
  return conn;
}

Connection *LinkMgr::FindFastLink() {
  Connection *conn = nullptr;
  int size = 0;
  for (const auto &iter : links) {
    if (iter.second->sendMetrics->sendMaxSize > size) {
      size = iter.second->sendMetrics->sendMaxSize;
      conn = iter.second;
    }
  }
  for (const auto &iter : remoteLinks) {
    if (iter.second->sendMetrics->sendMaxSize > size) {
      size = iter.second->sendMetrics->sendMaxSize;
      conn = iter.second;
    }
  }
  return conn;
}

void LinkMgr::ExactDeleteLink(const std::string &to, bool remoteLink) {
  Connection *conn = ExactFindLink(to, remoteLink);
  if (conn != nullptr) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "unLink]%s",
    //                        "fd:%d,to:%s,remote:%d", conn->fd, to.c_str(), remoteLink);
    CloseConnection(conn);
  } else {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "link not found]%s",
    //                        "to:%s,remote:%d", to.c_str(), remoteLink);
  }
}

void LinkMgr::DeleteAllLink(std::map<std::string, Connection *> *_links) {
  auto iter = _links->begin();
  while (iter != _links->end()) {
    Connection *conn = iter->second;
    // erase link
    if (conn->recvMsgBase != nullptr) {
      delete conn->recvMsgBase;
    }
    iter = _links->erase(iter);

    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "connection]%s",
    //                        "fd:%d,from:%s,to:%s,isRemote:%d", conn->fd, conn->from.c_str(), conn->to.c_str(),
    //                        conn->isRemote);
    delete conn;
  }
}

void LinkMgr::AddLink(Connection *conn) {
  if (conn == nullptr) {
    return;
  }
  Connection *tmpConn = ExactFindLink(conn->to, conn->isRemote);
  if (tmpConn != nullptr && tmpConn->isRemote == conn->isRemote) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "unLink]%s", "fd:%d,to:%s",
    //                        tmpConn->fd, tmpConn->to.c_str());
    CloseConnection(tmpConn);
  }

  if (conn->isRemote) {
    remoteLinks.emplace(conn->to, conn);
  } else {
    links.emplace(conn->to, conn);
  }
}

void LinkMgr::AddRemoteLink(Connection *conn) {
  auto iter = allRemoteLinks.find(conn->fd);
  if (iter != allRemoteLinks.end()) {
    return;
  }
  allRemoteLinks.emplace(conn->fd, conn);
}

void LinkMgr::DelRemoteLink(const Connection *conn) {
  auto iter = allRemoteLinks.find(conn->fd);
  if (iter != allRemoteLinks.end()) {
    allRemoteLinks.erase(iter);
  }

  if (!conn->timeoutRemoved && conn->isRemote &&
      (conn->recvMsgType == ParseType::KHTTP_RSP || conn->recvMsgType == ParseType::KHTTP_REQ)) {
    iter = httpRemoteLinks.find(conn->fd);
    if (iter != httpRemoteLinks.end()) {
      httpRemoteLinks.erase(iter);
    }
  }
}

int LinkMgr::GetRemoteLinkCount() const { return allRemoteLinks.size(); }

void LinkMgr::AddHttpRemoteLink(Connection *conn) {
  auto iter = httpRemoteLinks.find(conn->fd);
  if (iter != httpRemoteLinks.end()) {
    return;
  }
  httpRemoteLinks.emplace(conn->fd, conn);
}

void LinkMgr::SetLinkPriority(const std::string &to, bool remoteLink, ConnectionPriority pri) {
  Connection *conn = ExactFindLink(to, remoteLink);
  if (conn != nullptr && conn->isRemote == remoteLink) {
    conn->priority = pri;
  }
}

void LinkMgr::DeleteLinker(int fd) {
  auto iter = linkers.find(fd);
  if (iter == linkers.end()) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "not found linker]fd:%d", fd);
    return;
  }
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "erase linker]fd:%d", fd);
  auto _linkers = iter->second;
  auto iter2 = _linkers.begin();
  while (iter2 != _linkers.end()) {
    auto linkInfo = *iter2;
    if (linkInfo->delcb) {
      linkInfo->delcb(linkInfo->to, linkInfo->from);
    }
    iter2 = _linkers.erase(iter2);
    delete linkInfo;
  }
  linkers.erase(fd);
}

void LinkMgr::DeleteLinker(const std::string &to, int fd) {
  // if we run in double link pattern, link fd and send fd must be the same, send Exit message bind on this fd
  if (doubleLink) {
    DeleteLinker(fd);
    return;
  }

  // if we run in single link pattern, link fd and send fd may not be the same, we should send Exit message bind
  // on link fd and remote link fd. Here 'isExited' flag should be set true to avoid duplicate Exit message with
  // same aid.
  Connection *nonRemoteConn = LinkMgr::ExactFindLink(to, false);
  if (nonRemoteConn != nullptr) {
    nonRemoteConn->isExited = true;
    DeleteLinker(nonRemoteConn->fd);
    if (nonRemoteConn->fd != fd) {
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                    "delete linker bind on link fd]fd:%d,delete fd:%d", nonRemoteConn->fd, fd);
    }
  }

  Connection *remoteConn = LinkMgr::ExactFindLink(to, true);
  if (remoteConn != nullptr) {
    remoteConn->isExited = true;
    DeleteLinker(remoteConn->fd);
    if (remoteConn->fd != fd) {
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                    "delete linker bind on remote link fd]fd:%d,delete fd:%d", remoteConn->fd, fd);
    }
  }
}

void LinkMgr::DeleteAllLinker() {
  auto iter = linkers.begin();
  while (iter != linkers.end()) {
    // int fd = iter->first;
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "erase linker]fd:%d", fd);
    auto _linkers = iter->second;
    auto iter2 = _linkers.begin();
    while (iter2 != _linkers.end()) {
      auto linkInfo = *iter2;
      iter2 = _linkers.erase(iter2);
      delete linkInfo;
    }
    iter = linkers.erase(iter);
  }
}

LinkerInfo *LinkMgr::FindLinker(int fd, const AID &sAid, const AID &dAid) {
  auto iter = linkers.find(fd);
  if (iter == linkers.end()) {
    return nullptr;
  }
  auto _linkers = iter->second;
  auto iter2 = _linkers.begin();
  while (iter2 != _linkers.end()) {
    auto linkInfo = *iter2;
    if (linkInfo->from == sAid.Name() && linkInfo->to == dAid.Name()) {
      return linkInfo;
    }
    ++iter2;
  }
  return nullptr;
}

void LinkMgr::AddLinker(int fd, const AID &sAid, const AID &dAid, LinkerCallBack delcb) {
  LinkerInfo *linker = FindLinker(fd, sAid, dAid);
  if (linker != nullptr) {
    // find
    return;
  }
  linker = new (std::nothrow) LinkerInfo();
  if (linker == nullptr) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new LinkerInfo fail]%s",
    //                        "sAid:%s,dAid:%s", std::string(sAid).c_str(), std::string(dAid).c_str());
    return;
  }
  linker->from = sAid;
  linker->to = dAid;
  linker->fd = fd;
  linker->delcb = delcb;
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "add linker]fd:%d", fd);
  linkers[fd].insert(linker);
}

bool LinkMgr::SwapLinkerSocket(int fromFd, int toFd) {
  auto iter = linkers.find(fromFd);
  if (iter == linkers.end()) {
    // not found
    return false;
  }
  auto _linkers = iter->second;
  linkers.erase(fromFd);
  linkers[toFd] = _linkers;
  return true;
}

LinkMgr::~LinkMgr() {
  try {
    httpRemoteLinks.clear();
    allRemoteLinks.clear();
    DeleteAllLink(&(links));
    DeleteAllLink(&(remoteLinks));
    DeleteAllLinker();
  } catch (...) {
  }
}

LinkMgr *LinkMgr::GetLinkMgr() { return LinkMgr::linkMgr; }
void LinkMgr::SetLinkMgr(LinkMgr *alinkmgr) { LinkMgr::linkMgr = alinkmgr; }

void ConnectionUtil::SetSocketOperate(Connection *conn) {
  if (conn->socketOperate != nullptr) {
    return;
  }
#ifdef SSL_ENABLED

  if (openssl::IsSslEnabled()) {
    conn->socketOperate = new (std::nothrow) SSLSocketOperate();
    conn->type = ConnectionType::TYPE_SSL;
  } else {
    conn->socketOperate = new (std::nothrow) TCPSocketOperate();
  }
#else
  conn->socketOperate = new (std::nothrow) TCPSocketOperate();
#endif
  // BUS_OOM_EXIT(conn->socketOperate);
}

bool ConnectionUtil::ParseHeader(Connection *conn, uint32_t *recvLen, int *retval) {
  char *recvBuf = reinterpret_cast<char *>(&conn->recvHeader) + conn->recvLen;
  *retval = conn->socketOperate->Recv(conn, recvBuf, sizeof(MsgHeader) - conn->recvLen, *recvLen);
  if (*retval < 0) {
    conn->connState = ConnectionState::DISCONNECTING;
    conn->recvLen += (*recvLen);
    return false;
  }
  if ((*recvLen + conn->recvLen) != sizeof(MsgHeader)) {
    conn->recvLen += (*recvLen);
    return false;
  }
  conn->recvLen = 0;

  if (strncmp(conn->recvHeader.magic, MINDRT_MAGICID, sizeof(MINDRT_MAGICID) - 1) != 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "check magicid fail]%s",
    //                        "BUS_MAGICID:%s,recv magicID:%s", BUS_MAGICID.c_str(), magicID.c_str());
    conn->connState = ConnectionState::DISCONNECTING;
    return false;
  }
  EvbufMgr::HeaderNtoH(&conn->recvHeader);

  //  ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                "recvmsg]nameLen:%u,token:%u,fromLen:%u,bodyLen:%u", conn->recvHeader.nameLen,
  //                conn->recvHeader.token, conn->recvHeader.fromLen, conn->recvHeader.bodyLen);

  EvbufMgr::PrepareRecvMsg(conn);
  if (conn->connState == ConnectionState::DISCONNECTING) {
    return false;
  }
  return true;
}

// parse message from buffer.
bool ConnectionUtil::Parse(int fd, Connection *conn) {
  int retval;
  uint32_t recvLen;

  // run state machine
  switch (conn->recvState) {
    case State::MSG_HEADER:
      if (!ParseHeader(conn, &recvLen, &retval)) {
        return false;
      }
      conn->recvState = State::BODY;

    /* fall through */
    case State::BODY:
      retval = conn->socketOperate->Recvmsg(conn, &conn->recvMsg, conn->recvTotalLen);
      if (retval != static_cast<int>(conn->recvTotalLen)) {
        if (retval < 0) {
          conn->connState = ConnectionState::DISCONNECTING;
          return false;
        }
        conn->recvTotalLen -= retval;
        return false;
      }

      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "recvmsg]%s",
      //                          "name:%s,from:%s,to:%s", conn->recvMsgBase->name.c_str(), conn->recvFrom.c_str(),
      //                          conn->recvTo.c_str());

      conn->recvMsgBase->SetTo(AID((conn->recvTo)));
      conn->recvMsgBase->SetFrom(AID((conn->recvFrom)));
      conn->recvState = State::MSG_HEADER;
      break;
    default:
      return false;
      /* fall through */
  }  // end switch

  return true;
}

int ConnectionUtil::RecvKMsg(Connection *conn, IOMgr::MsgHandler msgHandler) {
  bool ok = Parse(conn->fd, conn);
  // if no message parsed, wait for next read
  if (!ok) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "no message parsed,wait for next read]fd:%d,recvState:%d", conn->fd, conn->recvState);
    if (conn->connState == ConnectionState::DISCONNECTING) {
      return -1;
    }
    return 0;
  }

  if (!conn->recvMsgBase->from.OK() || !conn->recvMsgBase->to.OK()) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "from/to is invalid]%s",
    //                        "from:%s,to:%s", std::string(conn->recvMsgBase->from).c_str(),
    //                        std::string(conn->recvMsgBase->to).c_str());
    conn->connState = ConnectionState::DISCONNECTING;
    return -1;
  }

  if (conn->to.empty()) {
    // remote link
    std::string fromUrl = conn->recvMsgBase->from;
    size_t index = fromUrl.find("@");
    if (index != std::string::npos) {
      conn->to = fromUrl.substr(index + 1);
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "new conn]%s",
      //      "fd:%d,to:%s",
      //                          conn->fd, conn->to.c_str());
      LinkMgr::linkMutex.lock();
      LinkMgr::GetLinkMgr()->SetLinkPriority(conn->to, false, ConnectionPriority::PRI_LOW);
      conn->connState = ConnectionState::CONNECTED;
      LinkMgr::GetLinkMgr()->AddLink(conn);
      LinkMgr::linkMutex.unlock();
    }
  }
  std::unique_ptr<MessageBase> msg(conn->recvMsgBase);
  conn->recvMsgBase = nullptr;

  // call msg handler if set
  if (msgHandler != nullptr) {
    msgHandler(std::move(msg));
  } else {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "mshandler was not found");
  }

  return 1;
}

void ConnectionUtil::CheckRecvMsgType(Connection *conn) {
  std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
  if (conn->recvMsgType != ParseType::UNKNOWN) {
    return;
  }

  std::string magicID = "";
  magicID.resize(sizeof(MINDRT_MAGICID) - 1);
  char *buf = const_cast<char *>(magicID.data());

  int size = conn->socketOperate->RecvPeek(conn, buf, sizeof(MINDRT_MAGICID) - 1);
  if (size < static_cast<int>(sizeof(MINDRT_MAGICID) - 1)) {
    if (size == 0) {
      //      ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                    "recvmsg]fd:%d,size:%d,magicSize:%d,errno:%d", conn->fd, size,
      //                    static_cast<int>(BUS_MAGICID.size()), errno);
      conn->connState = ConnectionState::DISCONNECTING;
    }
    return;
  }

  if (MINDRT_MAGICID == magicID) {
    conn->recvState = State::MSG_HEADER;
    conn->recvMsgType = ParseType::KMSG;
#ifdef HTTP_ENABLED
  } else {
    conn->recvMsgType = ("HTTP" == magicID) ? ParseType::KHTTP_RSP : ParseType::KHTTP_REQ;
    if (conn->isRemote) {
      LinkMgr::GetLinkMgr()->AddHttpRemoteLink(conn);
    }
#endif
  }
  return;
}

void ConnectionUtil::SocketEventHandler(int fd, uint32_t events, void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);

  if (fd != conn->fd) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "conn invalid reuse,del & close fd]fd:%d,connfd:%d,event:%u", fd, conn->fd, events);

    conn->recvEvloop->DelFdEvent(fd);
    conn->connState = ConnectionState::DISCONNECTING;
    if (conn->eventCallBack != nullptr) {
      conn->eventCallBack(conn);
    } else {
      // exit ?
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "eventCallBack is null]fd=%d,events=%u", fd, events);
    }

    return;
  }
  if (events & EPOLLOUT) {
    (void)conn->recvEvloop->ModifyFdEvent(fd, EPOLLIN | EPOLLHUP | EPOLLERR);
    if (conn->writeCallBack != nullptr) {
      conn->writeCallBack(conn);
    }
  }

  if (events & EPOLLIN) {
    if (conn->readCallBack != nullptr) {
      conn->readCallBack(conn);
    }
  }

  if (conn->connState == ConnectionState::DISCONNECTING ||
      (conn->recvMsgType != ParseType::KHTTP_REQ && conn->recvMsgType != ParseType::KHTTP_RSP &&
       (events & (uint32_t)(EPOLLHUP | EPOLLRDHUP | EPOLLERR)))) {
    // auto level = (conn->recvMsgType == ParseType::KMSG) ? HLOG_LEVEL_INFO : HLOG_LEVEL_DEBUG;
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, level, PID_LITEBUS_LOG, "event value]%s",
    //                        "fd:%d,events:%u,state:%u,errcode:%d,errno:%d,to:%s,type:%d,remote:%d", fd, events,
    //                        conn->connState, conn->errCode, errno, conn->to.c_str(), conn->recvMsgType,
    //                        conn->isRemote);

    conn->connState = ConnectionState::DISCONNECTING;
    if (conn->eventCallBack != nullptr) {
      conn->eventCallBack(conn);
    } else {
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "eventCallBack is null]fd=%d,events=%u", fd, events);
    }
  }
}

int ConnectionUtil::AddSockEventHandler(Connection *conn) {
  /* add to epoll */
  return conn->recvEvloop->AddFdEvent(conn->fd, EPOLLIN | EPOLLHUP | EPOLLRDHUP | EPOLLERR,
                                      ConnectionUtil::SocketEventHandler, reinterpret_cast<void *>(conn));
}

bool ConnectionUtil::ConnEstablishedDelAdd(Connection *conn, int fd, uint32_t events, int *soError, uint32_t error) {
  int retval;
  socklen_t len = sizeof(*soError);

  retval = conn->recvEvloop->DelFdEvent(fd);
  if (retval) {
    //  ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "DelFd fail]fd:%d,ev:%u", fd,
    //  events);
    return false;
  }
  retval = getsockopt(fd, SOL_SOCKET, SO_ERROR, soError, &len);
  if (retval) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "getsockopt fail]fd:%d,events:%u,errno:%d", fd, events, errno);
    *soError = errno;
  }
  if (*soError || error) {
    //    ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "onn establish fail]fd:%d,events:%u,soError:%d,epollError:%u", fd, events, *soError, error);
    return false;
  }
  retval = ConnectionUtil::AddSockEventHandler(conn);
  if (retval != MINDRT_OK) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "AddSockEventHandler fail]fd=%d,events=%u", fd, events);
    return false;
  }

  return true;
}

int ConnectionUtil::AddNewConnEventHandler(Connection *conn) {
  return conn->recvEvloop->AddFdEvent(conn->fd, EPOLLIN | EPOLLHUP | EPOLLERR, NewConnEventHandler,
                                      reinterpret_cast<void *>(conn));
}

void ConnectionUtil::CleanUp(int fd, Connection *conn) {
  if (LOG_CHECK_EVERY_N()) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "new con fail]%s",
    //                        "fd:%d,state:%u,errno:%d,to:%s,type:%d", fd, conn->connState, errno, conn->to.c_str(),
    //                        conn->recvMsgType);
  } else {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "new con fail]%s",
    //                        "fd:%d,state:%u,errno:%d,to:%s,type:%d", fd, conn->connState, errno, conn->to.c_str(),
    //                        conn->recvMsgType);
  }

  conn->connState = ConnectionState::DISCONNECTING;
  conn->eventCallBack(conn);

  return;
}

void ConnectionUtil::NewConnEventHandler(int fd, uint32_t events, void *context) {
  int retval;
  Connection *conn = reinterpret_cast<Connection *>(context);
  conn->socketOperate->NewConnEventHandler(fd, events, context);

  if (conn->connState == ConnectionState::DISCONNECTING) {
    CleanUp(fd, conn);
    return;
  } else if (conn->connState != ConnectionState::CONNECTED) {
    // The handshake is not complete
    return;
  }

  /* remove from epoll */
  retval = conn->recvEvloop->DelFdEvent(fd);
  if (retval) {
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "epoll remove connect handler fail]fd:%d", fd);
    return;
  }

  retval = ConnectionUtil::AddSockEventHandler(conn);
  if (retval != MINDRT_OK) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "AddSockEventHandler fail]fd:%d,events:%u", fd, events);
    CleanUp(fd, conn);
    return;
  }

  conn->writeCallBack(conn);

  ConnectionUtil::SocketEventHandler(fd, events, context);

  return;
}

void ConnectionUtil::CloseConnection(Connection *conn) {
  LinkMgr::linkMutex.lock();
  LinkMgr::GetLinkMgr()->CloseConnection(conn);
  LinkMgr::linkMutex.unlock();
}

Connection::Connection()
    : fd(-1),
      isRemote(false),
      isExited(false),
      type(ConnectionType::TYPE_TCP),
      recvState(MSG_HEADER),
      recvLen(0),
      recvMsgType(UNKNOWN),
      connState(INIT),
      errCode(0),
      priority(ConnectionPriority::PRI_HIGH) {
  socketOperate = nullptr;
#ifdef HTTP_ENABLED
  decoder = nullptr;
  sequence = 0;
  meetMaxClients = false;
  parseFailed = false;
#endif
  recvMsg.msg_control = nullptr;
  recvMsg.msg_controllen = 0;
  recvMsg.msg_flags = 0;
  recvMsg.msg_name = nullptr;
  recvMsg.msg_namelen = 0;
  recvMsg.msg_iov = recvIov;
  recvMsg.msg_iovlen = RECVMSG_IOVLEN;
  recvTotalLen = 0;
  recvMsgBase = nullptr;

  for (unsigned int i = 0; i < BUSMAGIC_LEN; i++) {
    if (i < sizeof(MINDRT_MAGICID) - 1) {
      sendHeader.magic[i] = MINDRT_MAGICID[i];
    } else {
      sendHeader.magic[i] = '\0';
    }
  }

  sendMsg.msg_control = nullptr;
  sendMsg.msg_controllen = 0;
  sendMsg.msg_flags = 0;
  sendMsg.msg_name = nullptr;
  sendMsg.msg_namelen = 0;
  sendMsg.msg_iov = sendIov;
  sendMsg.msg_iovlen = SENDMSG_IOVLEN;
  sendTotalLen = 0;
  sendMsgBase = nullptr;
  sendMetrics = nullptr;

  recvEvloop = nullptr;
  sendEvloop = nullptr;

  eventCallBack = nullptr;
  succCallBack = nullptr;
  writeCallBack = nullptr;
  readCallBack = nullptr;

  outBufferSize = 0;
  noCommTime = 0;
  timeoutRemoved = false;
#ifdef SSL_ENABLED
  ssl = nullptr;
#endif
}
Connection::~Connection() {
#ifdef HTTP_ENABLED
  if (decoder != nullptr) {
    delete decoder;
    decoder = nullptr;
  }
#endif
}

}  // namespace mindspore
