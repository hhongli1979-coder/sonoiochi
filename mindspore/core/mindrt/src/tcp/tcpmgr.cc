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

#include "tcp/tcpmgr.h"
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <atomic>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <csignal>
#include <memory>
#include <utility>

#include "tcp/tcp_socket.h"
#include "securec/include/securec.h"
#ifdef SSL_ENABLED
#include "ssl/openssl_wrapper.h"
#include "ssl/ssl_socket.h"
#endif
#include "actor/aid.h"
#include "actor/log.h"
#include "actor/msg.h"
#include "actor/sysmgr_actor.h"
#include "mindrt.hpp"
#include "utils/os_utils.h"

namespace mindspore {

constexpr size_t MAX_ENV_BOOLEAN_LENGTH = mindspore::os::ENV_VAR_MAX_LENGTH;

constexpr auto MAX_RECV_COUNT = 3;
constexpr auto MAX_RECYCLE_LINK_COUNT = 10;
constexpr auto MAX_REMOTE_LINK_COUNT_DEFAULT = 20000;
constexpr auto MAX_REMOTE_LINK_COUNT_MIN = 10000;
constexpr auto MAX_REMOTE_LINK_COUNT_MAX = 50000;
#ifdef HTTP_ENABLED
RecvCallBack TCPMgr::httpReqCb = nullptr;
RecvCallBack TCPMgr::httpRspCb = nullptr;
CheckConCallBack TCPMgr::httpConCheckCb = nullptr;
#endif

std::string TCPMgr::advertiseUrl;
bool TCPMgr::isHttpKmsg = false;
uint64_t TCPMgr::outTcpBufSize = 0;
IOMgr::MsgHandler TCPMgr::tcpMsgHandler;
int TCPMgr::maxRemoteLinkCount = MAX_REMOTE_LINK_COUNT_DEFAULT;

namespace tcpUtil {
int DoConnect(const std::string &to, Connection *conn, ConnectionCallBack eventCallBack,
              ConnectionCallBack writeCallBack, ConnectionCallBack readCallBack) {
  IOSockaddr addr;

  if (!SocketOperate::GetSockAddr(to, addr)) {
    return -1;
  }

  int fd = SocketOperate::CreateSocket(addr.sa.sa_family);
  if (fd < 0) {
    return -1;
  }

  conn->fd = fd;
  conn->eventCallBack = eventCallBack;
  conn->writeCallBack = writeCallBack;
  conn->readCallBack = readCallBack;

  int ret = TCPMgr::TcpConnect(conn, (struct sockaddr *)&addr, sizeof(addr));
  if (ret < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "socket connect fail]%s",
    //                        "fd:%d,to:%s", fd, to.c_str());
    close(fd);
    conn->fd = -1;
    return -1;
  }
  //
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "wait peer ack]%s",
  //                      "conSeq=%d,fd:%d,to:%s", conn->sequence, fd, to.c_str());
  return 0;
}

void CleanUp(int fd, Connection *conn, uint32_t error, int soError) {
  if (LOG_CHECK_EVERY_N()) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "connect fail]%s",
    //                        "fd:%d,to:%s,events:%u,errno:%d", fd, conn->to.c_str(), error, soError);
  } else {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "connect fail]%s",
    //                        "fd:%d,to:%s,events:%u,errno:%d", fd, conn->to.c_str(), error, soError);
  }

  conn->connState = ConnectionState::DISCONNECTING;
  conn->errCode = soError;
  conn->eventCallBack(conn);
  return;
}

void ConnEstablishedEvHandler(int fd, uint32_t events, void *context) {
  uint32_t error = events & (EPOLLERR | EPOLLHUP | EPOLLRDHUP);
  int soError = 0;
  Connection *conn = reinterpret_cast<Connection *>(context);
  conn->socketOperate->ConnEstablishedEventHandler(fd, events, context);
  if (conn->connState == ConnectionState::DISCONNECTING) {
#ifdef SSL_ENABLED
    if (conn->type == ConnectionType::TYPE_SSL && openssl::IsSslSupportDowngrade()) {
      if (!TCPMgr::ConnEstablishedSSL(conn, fd)) {
        CleanUp(fd, conn, error, soError);
        return;
      }
      if (conn->fd != fd) {
        (void)LinkMgr::GetLinkMgr()->SwapLinkerSocket(fd, conn->fd);
      }
      return;
    }
#endif
    CleanUp(fd, conn, error, soError);
    return;
  } else if (conn->connState != ConnectionState::CONNECTED) {
    return;
  }

  if (!ConnectionUtil::ConnEstablishedDelAdd(conn, fd, events, &soError, error)) {
    CleanUp(fd, conn, error, soError);
    return;
  }
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "connect succ]%s", "fd:%d,to:%s",
  //  fd,
  //                      conn->to.c_str());
  if (conn->writeCallBack) {
    conn->writeCallBack(conn);
  }
  return;
}

void OnAccept(int server, uint32_t events, void *arg) {
  if (events & (EPOLLHUP | EPOLLERR)) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "error
    //    event]serverfd:%d,events:%u",
    //                  server, events);
    return;
  }
  TCPMgr *tcpmgr = reinterpret_cast<TCPMgr *>(arg);
  if (tcpmgr->recvEvloop == nullptr) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "EvLoop is
    //    null]serverfd:%d,events:%u",
    //                  server, events);
    return;
  }

  // accept connection
  auto acceptFd = SocketOperate::Accept(server);
  if (acceptFd < 0) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "accept
    //    fail]serverfd:%d,events:%u",
    //                  server, events);
    return;
  }

  if (LinkMgr::GetLinkMgr()->GetRemoteLinkCount() >= TCPMgr::maxRemoteLinkCount) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "remote link overrun]serverfd:%d,events:%u,acceptFd:%d", server, events, acceptFd);
    close(acceptFd);
    acceptFd = -1;
    return;
  }

  Connection *conn = tcpmgr->CreateRemoteConn(acceptFd);
  if (conn == nullptr) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "new Connection fail]serverfd:%d,events:%u,acceptFd:%d", server, events, acceptFd);
    return;
  }

  ConnectionUtil::SetSocketOperate(conn);

  // register read event callback for server socket
  int retval = ConnectionUtil::AddNewConnEventHandler(conn);
  if (retval != MINDRT_OK) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "add acceptFd event fail]serverfd:%d,events:%u,acceptFd:%d", server, events, acceptFd);
    close(acceptFd);
    acceptFd = -1;
    delete conn->sendMetrics;
    delete conn;
    return;
  }
  LinkMgr::GetLinkMgr()->AddRemoteLink(conn);
}

void ConnectionSend(Connection *conn) {
  conn->noCommTime = 0;
  while (!conn->sendQueue.empty() || conn->sendTotalLen != 0) {
    if (conn->sendTotalLen == 0) {
      EvbufMgr::PrepareSendMsg(conn, conn->sendQueue.front(), TCPMgr::GetAdvertiseUrl(), TCPMgr::IsHttpKmsg());
      conn->sendQueue.pop();
    }

    int sendLen = conn->socketOperate->Sendmsg(conn, &conn->sendMsg, conn->sendTotalLen);
    if (sendLen > 0) {
      if (conn->sendTotalLen == 0) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "send succ]%s",
        //        "to:%s",
        //                            conn->to.c_str());
        // update metrics
        conn->sendMetrics->UpdateError(false);

        TCPMgr::SetTCPOutSize(TCPMgr::GetTCPOutSize() - conn->sendMsgBase->body.size());
        conn->outBufferSize -= conn->sendMsgBase->body.size();
        delete conn->sendMsgBase;
        conn->sendMsgBase = nullptr;
      }
    } else if (sendLen == 0) {
      // EAGAIN
      (void)conn->recvEvloop->ModifyFdEvent(conn->fd, EPOLLOUT | EPOLLIN | EPOLLHUP | EPOLLERR);
      break;
    } else {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "send fail]%s", "to:%s",
      //                          conn->to.c_str());
      // update metrics
      conn->sendMetrics->UpdateError(true, conn->errCode);

      conn->connState = ConnectionState::DISCONNECTING;
      break;
    }
  }
}

}  // namespace tcpUtil

TCPMgr::~TCPMgr() {
  try {
    FinishDestruct();
  } catch (...) {
  }
}

void TCPMgr::SendExitMsg(const std::string &from, const std::string &to) {
  if (tcpMsgHandler != nullptr) {
    std::unique_ptr<MessageBase> exitMsg(new (std::nothrow) MessageBase(MessageBase::Type::KEXIT));
    //  BUS_OOM_EXIT(exitMsg);

    exitMsg->SetFrom(AID(from));
    exitMsg->SetTo(AID(to));

    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "exit msg]%s",
    //    "from:%s,to:%s",
    //                        from.c_str(), to.c_str());
    // msg owner transferred to msg_handler
    tcpMsgHandler(std::move(exitMsg));
  }
}

void TCPMgr::RegisterMsgHandle(IOMgr::MsgHandler handler) { tcpMsgHandler = handler; }

void TCPMgr::InitRemoteLinkMaxSetting() {
  char *remoteLinkMaxEnv = getenv("LITEBUS_REMOTE_LINK_MAX");
  int count = MAX_REMOTE_LINK_COUNT_DEFAULT;
  if (remoteLinkMaxEnv != nullptr) {
    try {
      count = std::stoi(remoteLinkMaxEnv);
    } catch (...) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "stoi fail:%s", "%s",
      //                          remoteLinkMaxEnv);
      count = MAX_REMOTE_LINK_COUNT_DEFAULT;
    }
    if (count < MAX_REMOTE_LINK_COUNT_MIN || count > MAX_REMOTE_LINK_COUNT_MAX) {
      count = MAX_REMOTE_LINK_COUNT_DEFAULT;
    }
  }
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "remote link max set:%d", count);
  maxRemoteLinkCount = count;
}

bool TCPMgr::Init() {
  LinkMgr::SetLinkMgr(new (std::nothrow) LinkMgr());
  if (LinkMgr::GetLinkMgr() == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new LinkMgr failed");
    return false;
  }
  recvEvloop = new (std::nothrow) EvLoop();
  if (recvEvloop == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new recv evLoop failed");
    return false;
  }

  bool ok = recvEvloop->Init(TCP_RECV_EVLOOP_THREADNAME);
  if (!ok) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "recv evLoop init failed");
    delete recvEvloop;
    recvEvloop = nullptr;
    return false;
  }

  sendEvloop = new (std::nothrow) EvLoop();
  if (sendEvloop == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "new send evLoop failed");
    delete recvEvloop;
    recvEvloop = nullptr;
    return false;
  }
  ok = sendEvloop->Init(TCP_SEND_EVLOOP_THREADNAME);
  if (!ok) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "send evLoop init failed");
    delete recvEvloop;
    recvEvloop = nullptr;
    delete sendEvloop;
    sendEvloop = nullptr;
    return false;
  }

  if (GetHttpKmsgFlag() < 0) {
    char *httpKmsgEnv = getenv("LITEBUS_HTTPKMSG_ENABLED");
    if (httpKmsgEnv != nullptr && strlen(httpKmsgEnv) <= MAX_ENV_BOOLEAN_LENGTH &&
        (std::string(httpKmsgEnv) == "true" || std::string(httpKmsgEnv) == "1")) {
      isHttpKmsg = true;
    }
  } else {
    isHttpKmsg = (GetHttpKmsgFlag() == 0) ? false : true;
  }

  LinkMgr::GetLinkMgr()->SetLinkPattern(isHttpKmsg);
  //  ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "init succ]LITEBUS_HTTPKMSG_ENABLED:%d",
  //                isHttpKmsg);

  InitRemoteLinkMaxSetting();

  return true;
}

bool TCPMgr::StartIOServer(const std::string &url, const std::string &aAdvertiseUrl) {
  // create server socket
  serverFd = SocketOperate::listen(url);
  if (serverFd < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "listen fail]%s",
    //                        "url:%s,advertiseUrl:%s", url.c_str(), advertiseUrl.c_str());
    return false;
  }

  url_ = url;
  advertiseUrl = aAdvertiseUrl;

  if (advertiseUrl.empty()) {
    advertiseUrl = url_;
  }

  size_t index = url.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index != std::string::npos) {
    url_ = url.substr(index + sizeof(URL_PROTOCOL_IP_SEPARATOR) - 1);
  }

  index = advertiseUrl.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index != std::string::npos) {
    advertiseUrl = advertiseUrl.substr(index + sizeof(URL_PROTOCOL_IP_SEPARATOR) - 1);
  }

  // register read event callback for server socket
  int retval =
    recvEvloop->AddFdEvent(serverFd, EPOLLIN | EPOLLHUP | EPOLLERR, tcpUtil::OnAccept, reinterpret_cast<void *>(this));
  if (retval != MINDRT_OK) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "add server event fail]%s",
    //                        "url:%s,advertiseUrl:%s", url.c_str(), advertiseUrl.c_str());
    return false;
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "start server succ]%s",
  //                      "fd:%d,url:%s,advertiseUrl:%s", serverFd, url.c_str(), advertiseUrl.c_str());

  return true;
}

void TCPMgr::ReadCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  int count = 0;
  int retval;

  do {
    retval = RecvMsg(conn);
    ++count;
  } while (retval > 0 && count < MAX_RECV_COUNT);

  return;
}

void TCPMgr::EventCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);

  if (conn->connState == ConnectionState::CONNECTED) {
    LinkMgr::linkMutex.lock();
    tcpUtil::ConnectionSend(conn);
    LinkMgr::linkMutex.unlock();

  } else if (conn->connState == ConnectionState::DISCONNECTING) {
    LinkMgr::linkMutex.lock();
    outTcpBufSize -= conn->outBufferSize;
    LinkMgr::GetLinkMgr()->CloseConnection(conn);
    LinkMgr::linkMutex.unlock();
  }
}

void TCPMgr::WriteCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  if (conn->connState == ConnectionState::CONNECTED) {
    LinkMgr::linkMutex.lock();
    tcpUtil::ConnectionSend(conn);
    LinkMgr::linkMutex.unlock();
  }
}

int TCPMgr::RecvMsg(Connection *conn) {
  ConnectionUtil::CheckRecvMsgType(conn);

  switch (conn->recvMsgType) {
    case ParseType::KMSG:
      if (!isHttpKmsg) {
        return ConnectionUtil::RecvKMsg(conn, tcpMsgHandler);
      } else {
        conn->connState = ConnectionState::DISCONNECTING;
        return -1;
      }
#ifdef HTTP_ENABLED
    case ParseType::KHTTP_REQ:
      if (httpReqCb) {
        conn->noCommTime = 0;
        return httpReqCb(conn, tcpMsgHandler);
      } else {
        conn->connState = ConnectionState::DISCONNECTING;
        return -1;
      }
    case ParseType::KHTTP_RSP:
      if (httpRspCb) {
        conn->noCommTime = 0;
        return httpRspCb(conn, tcpMsgHandler);
      } else {
        conn->connState = ConnectionState::DISCONNECTING;
        return -1;
      }
#endif
    default:
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "fd:%d,recvMsgType:%d",
      //      conn->fd,
      //                    conn->recvMsgType);
      return 0;
  }
}

bool TCPMgr::ConnEstablishedSSL(Connection *conn, int fd) {
  if (LOG_CHECK_EVERY_N()) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "connect downgrade]%s",
    //    "to:%s",
    //                        conn->to.c_str());
  } else {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "connect downgrade]%s",
    //    "to:%s",
    //                        conn->to.c_str());
  }

  conn->recvEvloop->DelFdEvent(fd);
  conn->socketOperate->Close(conn);
  delete conn->socketOperate;

  conn->recvMsgType = UNKNOWN;
  conn->connState = INIT;
  conn->type = ConnectionType::TYPE_TCP;
  conn->socketOperate = new (std::nothrow) TCPSocketOperate();
  // BUS_OOM_EXIT(conn->socketOperate);
  int ret = tcpUtil::DoConnect(conn->to, conn, TCPMgr::EventCallBack, TCPMgr::WriteCallBack, TCPMgr::ReadCallBack);
  if (ret < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "fail to connect
    //    downgrade]%s",
    //                        "to:%s", conn->to.c_str());
    return false;
  }

  return true;
}

int TCPMgr::AddConnEstablishedHandler(Connection *conn) {
  /* add to epoll */
  return conn->recvEvloop->AddFdEvent(conn->fd, (uint32_t)(EPOLLOUT | EPOLLHUP | EPOLLRDHUP | EPOLLERR),
                                      tcpUtil::ConnEstablishedEvHandler, reinterpret_cast<void *>(conn));
}

int TCPMgr::TcpConnect(Connection *conn, const struct sockaddr *sa, socklen_t saLen) {
  int retval;
  uint16_t localPort;

  retval = SocketOperate::Connect(conn->fd, sa, saLen, localPort);
  if (retval != MINDRT_OK) {
    return MINDRT_ERROR;
  }

  // init metrics
  if (conn->sendMetrics == nullptr) {
    conn->sendMetrics = new (std::nothrow) SendMetrics();
    if (conn->sendMetrics == nullptr) {
      return MINDRT_ERROR;
    }
  }

  /* add to epoll */
  retval = AddConnEstablishedHandler(conn);

  if (retval != MINDRT_OK) {
    if (conn->sendMetrics != nullptr) {
      delete conn->sendMetrics;
      conn->sendMetrics = nullptr;
    }
    return MINDRT_ERROR;
  }

  return MINDRT_OK;
}

void TCPMgr::Send(MessageBase *msg, const TCPMgr *tcpmgr, bool remoteLink, bool isExactNotRemote) {
  std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
  // search connection by the target address
  Connection *conn = LinkMgr::GetLinkMgr()->FindLink(msg->to.Url(), remoteLink, isExactNotRemote);
  if (conn == nullptr) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                        "send,not foud link and to connect]%s", "from:%s,to:%s,remoteLink:%d",
    //                        advertiseUrl.c_str(), msg->to.Url().c_str(), remoteLink);
    if (remoteLink && (!isExactNotRemote)) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                          "send,not foud remote link and send fail]%s", "name:%s,from:%s,to:%s",
      //                          msg->name.c_str(), advertiseUrl.c_str(), msg->to.Url().c_str());
      delete msg;
      return;
    }
    conn = tcpmgr->CreateSendMsgConn(msg);
    if (conn == nullptr) {
      return;
    }
    LinkMgr::GetLinkMgr()->AddLink(conn);
  }

  if (!conn->isRemote && !isExactNotRemote && conn->priority == ConnectionPriority::PRI_LOW) {
    Connection *remoteConn = LinkMgr::GetLinkMgr()->ExactFindLink(msg->to.Url(), true);
    if (remoteConn != nullptr && remoteConn->connState == ConnectionState::CONNECTED) {
      conn = remoteConn;
    }
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "sendmsg]%s",
  //                      "fd:%d,name:%s,from:%s,to:%s", conn->fd, msg->name.c_str(), advertiseUrl.c_str(),
  //                      msg->to.Url().c_str());
  if (conn->sendTotalLen == 0) {
    EvbufMgr::PrepareSendMsg(conn, msg, advertiseUrl, isHttpKmsg);
  } else {
    conn->sendQueue.emplace(msg);
  }
  if (conn->connState == ConnectionState::CONNECTED) {
    tcpUtil::ConnectionSend(conn);
  }
}

void TCPMgr::SendByRecvLoop(MessageBase *msg, const TCPMgr *tcpmgr, bool remoteLink, bool isExactNotRemote) {
  recvEvloop->AddFuncToEvLoop(
    [msg, tcpmgr, remoteLink, isExactNotRemote] { TCPMgr::Send(msg, tcpmgr, remoteLink, isExactNotRemote); });
}

Connection *TCPMgr::FindSendMsgConn(MessageBase *msg, bool remoteLink, bool exactNotRemote) {
  Connection *conn = LinkMgr::GetLinkMgr()->FindLink(msg->to.Url(), remoteLink, exactNotRemote);
  if (conn == nullptr) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                        "send,not foud link and to connect]%s", "from:%s,to:%s,remoteLink:%d",
    //                        advertiseUrl.c_str(), msg->to.Url().c_str(), remoteLink);

    if (remoteLink && (!exactNotRemote)) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                          "send,not foud remote link and send fail]%s", "name:%s,from:%s,to:%s",
      //                          msg->name.c_str(), advertiseUrl.c_str(), msg->to.Url().c_str());
      auto *ptr = msg;
      delete ptr;
      ptr = nullptr;
      return nullptr;
    }
    this->SendByRecvLoop(msg, this, remoteLink, exactNotRemote);
    return nullptr;
  }
  return conn;
}

int TCPMgr::Send(MessageBase *msg, bool remoteLink, bool isExactNotRemote) {
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "sendmsg]%s",
  //                      "remoteLink:%d,isExactNotRemote:%d,name:%s,from:%s,to:%s", remoteLink, isExactNotRemote,
  //                      msg->name.c_str(), advertiseUrl.c_str(), msg->to.Url().c_str());

  return sendEvloop->AddFuncToEvLoop([msg, this, remoteLink, isExactNotRemote] {
    std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
    // search connection by the target address
    bool exactNotRemote = isHttpKmsg || isExactNotRemote;
    Connection *conn = this->FindSendMsgConn(msg, remoteLink, exactNotRemote);
    if (conn == nullptr) {
      return;
    }
    if (conn->connState != CONNECTED && conn->sendQueue.size() >= SENDMSG_QUEUELEN) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "msg dropped,%s",
      //                          "name:%s,fd:%d,to:%s,remote:%d", msg->name.c_str(), conn->fd, conn->to.c_str(),
      //                          conn->isRemote);
      auto *ptr = msg;
      delete ptr;
      ptr = nullptr;

      return;
    }
    if (conn->connState == ConnectionState::CLOSE || conn->connState == ConnectionState::DISCONNECTING) {
      this->SendByRecvLoop(msg, this, remoteLink, exactNotRemote);
      return;
    }

    if (!conn->isRemote && !exactNotRemote && conn->priority == ConnectionPriority::PRI_LOW) {
      Connection *remoteConn = LinkMgr::GetLinkMgr()->ExactFindLink(msg->to.Url(), true);
      if (remoteConn != nullptr && remoteConn->connState == ConnectionState::CONNECTED) {
        conn = remoteConn;
      }
    }

    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "sendmsg]%s",
    //                        "fd:%d,name:%s,from:%s,to:%s", conn->fd, msg->name.c_str(), advertiseUrl.c_str(),
    //                        msg->to.Url().c_str());
    outTcpBufSize += msg->body.size();
    if (conn->sendTotalLen == 0) {
      EvbufMgr::PrepareSendMsg(conn, msg, advertiseUrl, isHttpKmsg);
    } else {
      conn->sendQueue.emplace(msg);
    }
    if (conn->connState == ConnectionState::CONNECTED) {
      tcpUtil::ConnectionSend(conn);
    }
  });
}

void TCPMgr::CollectMetrics() {
  sendEvloop->AddFuncToEvLoop([this] {
    LinkMgr::linkMutex.lock();
    Connection *maxConn = LinkMgr::GetLinkMgr()->FindMaxLink();
    Connection *fastConn = LinkMgr::GetLinkMgr()->FindFastLink();

    if (tcpMsgHandler != nullptr) {
      IntTypeMetrics intMetrics;
      StringTypeMetrics stringMetrics;
      bool needSendMetrics = false;

      if (maxConn != nullptr) {
        intMetrics.push(maxConn->fd);
        intMetrics.push(maxConn->errCode);
        intMetrics.push(maxConn->sendMetrics->sendSum);
        intMetrics.push(maxConn->sendMetrics->sendMaxSize);
        stringMetrics.push(maxConn->to);
        stringMetrics.push(maxConn->sendMetrics->lastSucMsgName);
        stringMetrics.push(maxConn->sendMetrics->lastFailMsgName);
        needSendMetrics = true;
      }
      if (fastConn != nullptr && fastConn->Different(maxConn)) {
        intMetrics.push(fastConn->fd);
        intMetrics.push(fastConn->errCode);
        intMetrics.push(fastConn->sendMetrics->sendSum);
        intMetrics.push(fastConn->sendMetrics->sendMaxSize);
        stringMetrics.push(fastConn->to);
        stringMetrics.push(fastConn->sendMetrics->lastSucMsgName);
        stringMetrics.push(fastConn->sendMetrics->lastFailMsgName);
        needSendMetrics = true;
      }
      if (needSendMetrics) {
        std::unique_ptr<MetricsMessage> metricMessage(
          new (std::nothrow) MetricsMessage(AID(), SYSMGR_ACTOR_NAME, METRICS_SEND_MSGNAME, intMetrics, stringMetrics));
        // BUS_OOM_EXIT(metricMessage);

        std::unique_ptr<MessageLocal> localMsg(new (std::nothrow) MessageLocal(
          AID(), AID(SYSMGR_ACTOR_NAME), METRICS_SEND_MSGNAME, metricMessage.release()));
        //  BUS_OOM_EXIT(localMsg);
        // msg owner transferred to msg_handler
        tcpMsgHandler(std::move(localMsg));
      }
    }

    LinkMgr::GetLinkMgr()->RefreshMetrics();

    LinkMgr::linkMutex.unlock();
  });
}

int TCPMgr::Send(std::unique_ptr<MessageBase> &&msg, bool remoteLink, bool isExactNotRemote) {
  return Send(msg.release(), remoteLink, isExactNotRemote);
}

void TCPMgr::Link(const AID &sAid, const AID &dAid) {
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "link]%s", "sAid:%s,dAid:%s",
  //                      std::string(sAid).c_str(), std::string(dAid).c_str());

  recvEvloop->AddFuncToEvLoop([sAid, dAid, this] {
    std::string to = dAid.Url();
    std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
    // search connection by the target address
    Connection *conn = LinkMgr::GetLinkMgr()->FindLink(to, false, isHttpKmsg);
    if (conn == nullptr) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "not found link]%s",
      //                          "sAid:%s,dAid:%s", std::string(sAid).c_str(), std::string(dAid).c_str());
      conn = new (std::nothrow) Connection();
      if (conn == nullptr) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
        //                            "new Connection fail and link fail]%s", "sAid:%s,dAid:%s",
        //                            std::string(sAid).c_str(), std::string(dAid).c_str());
        SendExitMsg(sAid, dAid);
        return;
      }
      conn->from = advertiseUrl;
      conn->to = to;

      conn->recvEvloop = this->recvEvloop;
      conn->sendEvloop = this->sendEvloop;
      ConnectionUtil::SetSocketOperate(conn);

      int ret = tcpUtil::DoConnect(to, conn, TCPMgr::EventCallBack, TCPMgr::WriteCallBack, TCPMgr::ReadCallBack);
      if (ret < 0) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
        //                            "connection fail and link fail]%s", "sAid:%s,dAid:%s", std::string(sAid).c_str(),
        //                            std::string(dAid).c_str());
        SendExitMsg(sAid, dAid);
        if (conn->socketOperate != nullptr) {
          delete conn->socketOperate;
          conn->socketOperate = nullptr;
        }
        delete conn;
        return;
      }
      LinkMgr::GetLinkMgr()->AddLink(conn);
    }

    LinkMgr::GetLinkMgr()->AddLinker(conn->fd, sAid, dAid, SendExitMsg);

    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "link]%s",
    //                        "fd:%d,sAid:%s,dAid:%s,remote:%d", conn->fd, std::string(sAid).c_str(),
    //                        std::string(dAid).c_str(), conn->isRemote);
  });
}

void TCPMgr::UnLink(const AID &dAid) {
  recvEvloop->AddFuncToEvLoop([dAid] {
    std::string to = dAid.Url();
    std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
    if (isHttpKmsg) {
      // When application has set 'LITEBUS_HTTPKMSG_ENABLED',it means sending-link is in links map
      // while accepting-link is differently in remoteLinks map. So we only need to delete link in exact links.
      LinkMgr::GetLinkMgr()->ExactDeleteLink(to, false);
    } else {
      // When application hasn't set 'LITEBUS_HTTPKMSG_ENABLED',it means sending-link and accepting-link is
      // shared
      // So we need to delete link in both links map and remote-links map.
      LinkMgr::GetLinkMgr()->ExactDeleteLink(to, false);
      LinkMgr::GetLinkMgr()->ExactDeleteLink(to, true);
    }
  });
}

void TCPMgr::DoReConnectConn(Connection *conn, std::string to, const AID &sAid, const AID &dAid, int oldFd) {
  if (!isHttpKmsg && !conn->isRemote) {
    Connection *remoteConn = LinkMgr::GetLinkMgr()->ExactFindLink(to, true);
    // We will close remote link in rare cases where sending-link and accepting link coexists
    // simultaneously.
    if (remoteConn != nullptr) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                          "reconnect, close remote connect]%s", "fd:%d,sAid:%s,dAid:%s,remote:%d,connState:%d",
      //                          remoteConn->fd, std::string(sAid).c_str(), std::string(dAid).c_str(),
      //                          remoteConn->isRemote, remoteConn->connState);
      LinkMgr::GetLinkMgr()->CloseConnection(remoteConn);
    }
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "reconnect, close old connect]%s",
  //                      "fd:%d,sAid:%s,dAid:%s,remote:%d,connState:%d", conn->fd, std::string(sAid).c_str(),
  //                      std::string(dAid).c_str(), conn->isRemote, conn->connState);

  oldFd = conn->fd;

  conn->recvEvloop->DelFdEvent(conn->fd);
  conn->socketOperate->Close(conn);

  conn->fd = -1;
  conn->recvLen = 0;

  conn->recvTotalLen = 0;
  conn->recvMsgType = UNKNOWN;
  conn->connState = INIT;
  if (conn->sendTotalLen != 0 && conn->sendMsgBase != nullptr) {
    delete conn->sendMsgBase;
  }
  conn->sendMsgBase = nullptr;
  conn->sendTotalLen = 0;

  if (conn->recvTotalLen != 0 && conn->recvMsgBase != nullptr) {
    delete conn->recvMsgBase;
  }
  conn->recvMsgBase = nullptr;
  conn->recvTotalLen = 0;

  conn->recvState = State::MSG_HEADER;
}

Connection *TCPMgr::CreateRemoteConn(int acceptFd) {
  Connection *conn = new (std::nothrow) Connection();
  if (conn == nullptr) {
    close(acceptFd);
    acceptFd = -1;
    return nullptr;
  }

  // init metrics
  conn->sendMetrics = new (std::nothrow) SendMetrics();
  if (conn->sendMetrics == nullptr) {
    close(acceptFd);
    acceptFd = -1;
    delete conn;
    return nullptr;
  }

  conn->fd = acceptFd;
  conn->from = TCPMgr::GetAdvertiseUrl();
  conn->peer = SocketOperate::GetFdPeer(acceptFd);

  conn->isRemote = true;
  conn->recvEvloop = this->recvEvloop;
  conn->sendEvloop = this->sendEvloop;

  conn->eventCallBack = TCPMgr::EventCallBack;
  conn->writeCallBack = TCPMgr::WriteCallBack;
  conn->readCallBack = TCPMgr::ReadCallBack;
  return conn;
}

Connection *TCPMgr::CreateDefaultConn(std::string to) {
  Connection *conn = new (std::nothrow) Connection();
  if (conn == nullptr) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "new Connection fail and reconnect fail]%s", "to:%s", to.c_str());
    return conn;
  }
  conn->from = advertiseUrl;
  conn->to = to;
  conn->recvEvloop = this->recvEvloop;
  conn->sendEvloop = this->sendEvloop;
  ConnectionUtil::SetSocketOperate(conn);
  return conn;
}

Connection *TCPMgr::CreateSendMsgConn(MessageBase *msg) const {
  Connection *conn = new (std::nothrow) Connection();
  if (conn == nullptr) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "send,new Connection fail and send fail]%s", "name:%s,from:%s,to:%s", msg->name.c_str(),
    //                        advertiseUrl.c_str(), msg->to.Url().c_str());
    delete msg;
    return nullptr;
  }
  conn->from = advertiseUrl;
  conn->to = msg->to.Url();
  conn->recvEvloop = this->recvEvloop;
  conn->sendEvloop = this->sendEvloop;
  ConnectionUtil::SetSocketOperate(conn);

  int ret = tcpUtil::DoConnect(msg->to.Url(), conn, TCPMgr::EventCallBack, TCPMgr::WriteCallBack, TCPMgr::ReadCallBack);
  if (ret < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                        "send,connection fail and send fail]%s", "name:%s,from:%s,to:%s", msg->name.c_str(),
    //                        advertiseUrl.c_str(), msg->to.Url().c_str());
    if (conn->socketOperate != nullptr) {
      delete conn->socketOperate;
      conn->socketOperate = nullptr;
    }
    delete conn;
    delete msg;
    return nullptr;
  }
  return conn;
}

void TCPMgr::Reconnect(const AID &sAid, const AID &dAid) {
  sendEvloop->AddFuncToEvLoop([sAid, dAid, this] {
    std::string to = dAid.Url();
    std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
    Connection *conn = LinkMgr::GetLinkMgr()->FindLink(to, false, isHttpKmsg);
    if (conn != nullptr) {
      conn->connState = ConnectionState::CLOSE;
    }

    recvEvloop->AddFuncToEvLoop([sAid, dAid, this] {
      std::string to = dAid.Url();
      int oldFd = -1;
      std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
      Connection *conn = LinkMgr::GetLinkMgr()->FindLink(to, false, isHttpKmsg);
      if (conn != nullptr) {
        // connection already exist
        DoReConnectConn(conn, to, sAid, dAid, oldFd);
      } else {
        // create default connection
        conn = CreateDefaultConn(to);
        if (conn == nullptr) {
          return;
        }
      }
      int ret = tcpUtil::DoConnect(to, conn, TCPMgr::EventCallBack, TCPMgr::WriteCallBack, TCPMgr::ReadCallBack);
      if (ret < 0) {
        if (conn->socketOperate != nullptr) {
          delete conn->socketOperate;
          conn->socketOperate = nullptr;
        }
        if (oldFd != -1) {
          conn->fd = oldFd;
        }
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
        //                            "connect fail and reconnect fail]%s", "sAid:%s,dAid:%s",
        //                            std::string(sAid).c_str(), std::string(dAid).c_str());
        LinkMgr::GetLinkMgr()->CloseConnection(conn);
        return;
      }
      if (oldFd != -1) {
        if (LinkMgr::GetLinkMgr()->SwapLinkerSocket(oldFd, conn->fd)) {
          MS_LOG(INFO) << "temp code";
        }
        // else not found
      } else {
        LinkMgr::GetLinkMgr()->AddLink(conn);
      }
      LinkMgr::GetLinkMgr()->AddLinker(conn->fd, sAid, dAid, SendExitMsg);
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "reconnect]%s",
      //                          "fd:%d,sAid:%s,dAid:%s", conn->fd, std::string(sAid).c_str(),
      //                          std::string(dAid).c_str());
    });
  });
}

void TCPMgr::Finish() {
  if (sendEvloop != nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "delete send event loop");
    sendEvloop->Finish();
    delete sendEvloop;
    sendEvloop = nullptr;
  }

  if (recvEvloop != nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "delete recv event loop");
    recvEvloop->Finish();
    delete recvEvloop;
    recvEvloop = nullptr;
  }

  if (serverFd > 0) {
    close(serverFd);
    serverFd = -1;
  }
}

void TCPMgr::FinishDestruct() { Finish(); }

uint64_t TCPMgr::GetOutBufSize() { return outTcpBufSize; }

uint64_t TCPMgr::GetTCPOutSize() { return outTcpBufSize; }

void TCPMgr::SetTCPOutSize(uint64_t size) { outTcpBufSize = size; }

uint64_t TCPMgr::GetInBufSize() { return 1; }

std::string TCPMgr::GetAdvertiseUrl() { return advertiseUrl; }

bool TCPMgr::IsHttpKmsg() { return isHttpKmsg; }

#ifdef HTTP_ENABLED
void TCPMgr::RegisterRecvHttpCallBack(RecvCallBack reqCb, RecvCallBack rspCb, CheckConCallBack conCheckCb) {
  httpReqCb = reqCb;
  httpRspCb = rspCb;
  httpConCheckCb = conCheckCb;
}

// for http reply
int TCPMgr::Send(MessageBase *msg, Connection *connection, int conSeq) {
  return recvEvloop->AddFuncToEvLoop([msg, connection, conSeq]() mutable {
    std::lock_guard<std::mutex> lock(LinkMgr::linkMutex);
    if (httpConCheckCb(conSeq)) {
      connection->sendQueue.emplace(msg);
      tcpUtil::ConnectionSend(connection);
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "send reply
      //      successfully]%s",
      //                          "fd=%d, conSeq=%d", connection->fd, connection->sequence);
    } else {
      delete msg;
      msg = nullptr;
    }
  });
}
#endif

void TCPMgr::LinkRecycleCheck(int recyclePeroid) {
  (void)recvEvloop->AddFuncToEvLoop([recyclePeroid] {
    Connection *conn = nullptr;
    int idleConnCount = 0;
    auto iter = LinkMgr::GetLinkMgr()->httpRemoteLinks.begin();
    while (iter != LinkMgr::GetLinkMgr()->httpRemoteLinks.end()) {
      conn = iter->second;
      conn->noCommTime++;
      if ((conn->noCommTime > recyclePeroid) && (idleConnCount <= MAX_RECYCLE_LINK_COUNT)) {
        //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "timeout conn]%s",
        //                            "fd:%d,to:%s,peer:%s", conn->fd, conn->to.c_str(), conn->peer.c_str());
        iter = LinkMgr::GetLinkMgr()->httpRemoteLinks.erase(iter);
        conn->timeoutRemoved = true;
        conn->connState = ConnectionState::DISCONNECTING;
        if (conn->eventCallBack != nullptr) {
          conn->eventCallBack(conn);
        }
        idleConnCount++;
      } else {
        ++iter;
      }
    }
  });
}

}  // namespace mindspore
