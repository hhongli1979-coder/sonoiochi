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

#ifndef __LITEBUS_LINKMGR_H__
#define __LITEBUS_LINKMGR_H__

#include <sys/socket.h>
#include <map>
#include <queue>
#include <set>
#include <string>
#include "securec/include/securec.h"
#include "actor/iomgr.h"
#include "evloop/evloop.h"
#include "iomgr/socket_operate.h"
#ifdef SSL_ENABLED
#include "openssl/ssl.h"
#endif

namespace mindspore {

class Connection;

namespace http {
class HttpParser;
}

using LinkerCallBack = void (*)(const std::string &from, const std::string &to);

using ConnectionCallBack = void (*)(void *conn);

constexpr int SENDMSG_IOVLEN = 5;
constexpr int RECVMSG_IOVLEN = 4;

constexpr unsigned int BUSMAGIC_LEN = sizeof(MINDRT_MAGICID) - 1;
constexpr int SENDMSG_QUEUELEN = 1024;
constexpr int SENDMSG_DROPED = -1;

constexpr size_t MAX_KMSG_FROM_LEN = 1024;
constexpr size_t MAX_KMSG_TO_LEN = 1024;
constexpr size_t MAX_KMSG_NAME_LEN = 1024;
constexpr size_t MAX_KMSG_BODY_LEN = 104857600;

enum ParseType { KMSG = 1, KHTTP_REQ, KHTTP_RSP, UNKNOWN };

enum State { MAGICID = 1, MSG_HEADER, NAME, TO, FROM, BODY };

enum ConnectionState { INIT = 1, CONNECTING, CONNECTED, DISCONNECTING, CLOSE };

enum ConnectionType { TYPE_TCP = 1, TYPE_SSL };

enum ConnectionPriority { PRI_LOW = 1, PRI_HIGH };

struct MsgHeader {
  MsgHeader() : nameLen(0), token(0), fromLen(0), bodyLen(0) {
    for (unsigned int i = 0; i < BUSMAGIC_LEN; i++) {
      if (i < sizeof(MINDRT_MAGICID) - 1) {
        magic[i] = MINDRT_MAGICID[i];
      } else {
        magic[i] = '\0';
      }
    }
  }
  char magic[BUSMAGIC_LEN];
  uint32_t nameLen;
  uint32_t token;
  uint32_t fromLen;
  uint32_t bodyLen;
};

struct SendMetrics {
  SendMetrics()
      : sendSum(0), sendMaxSize(0), errCode(0), lastSucMsgName(""), lastFailMsgName(""), lastSendMsgName("") {}

  void UpdateMax(int size) {
    sendSum++;
    if (size > sendMaxSize) {
      sendMaxSize = size;
    }
  }

  void UpdateName(const std::string &name) { lastSendMsgName = name; }

  void UpdateError(bool fail, int err = 0) {
    if (fail) {
      lastFailMsgName = lastSendMsgName;
      errCode = err;
    } else {
      lastSucMsgName = lastSendMsgName;
    }
  }

  void Refresh() {
    sendSum = 0;
    sendMaxSize = 0;
    errCode = 0;
    lastSucMsgName = "";
    lastFailMsgName = "";
    lastSendMsgName = "";
  }

  int sendSum;
  int sendMaxSize;
  int errCode;
  std::string lastSucMsgName;
  std::string lastFailMsgName;
  std::string lastSendMsgName;
};

class Connection {
 public:
  Connection();
  Connection(const Connection &) = delete;
  Connection &operator=(const Connection &) = delete;
  ~Connection();
  bool Different(const Connection *that) { return !(that != nullptr && that->to == to && that->isRemote == isRemote); }

  int fd;
  bool isRemote;
  bool isExited;
  ConnectionType type;
  // "tcp://ip:port"
  std::string from;
  std::string to;
  std::string peer;

  SocketOperate *socketOperate;

  State recvState;

  std::string recvTo;
  std::string recvFrom;
  uint32_t recvLen;

  MsgHeader recvHeader;
  struct msghdr recvMsg;
  struct iovec recvIov[RECVMSG_IOVLEN];
  uint32_t recvTotalLen;
  MessageBase *recvMsgBase;

  std::string sendTo;
  std::string sendFrom;

  MsgHeader sendHeader;
  struct msghdr sendMsg;
  struct iovec sendIov[SENDMSG_IOVLEN];
  uint32_t sendTotalLen;

  SendMetrics *sendMetrics;

  MessageBase *sendMsgBase;
  ParseType recvMsgType;

  EvLoop *recvEvloop;
  EvLoop *sendEvloop;

  ConnectionCallBack eventCallBack;
  ConnectionCallBack succCallBack;
  ConnectionCallBack writeCallBack;
  ConnectionCallBack readCallBack;

  ConnectionState connState;

  std::queue<MessageBase *> sendQueue;
#ifdef HTTP_ENABLED
  http::HttpParser *decoder;
  int sequence;
  bool meetMaxClients;
  bool parseFailed;
#endif

  uint64_t outBufferSize;
#ifdef SSL_ENABLED
  SSL *ssl;
#endif

  int errCode;
  ConnectionPriority priority;
  int noCommTime;
  bool timeoutRemoved;
};

struct LinkerInfo {
  int fd;
  // actorname@tcp://ip:port
  std::string from;
  std::string to;
  LinkerCallBack delcb;  // del call back
};

class connectionUtil;

class LinkMgr {
 public:
  LinkMgr() : doubleLink(false) {}
  ~LinkMgr();

  void CloseConnection(Connection *conn);
  void SetLinkPattern(bool linkPattern);

  // link mgr
  bool SwapLinkerSocket(int fromFd, int toFd);
  void AddLinker(int fd, const AID &sAid, const AID &dAid, LinkerCallBack delcb);
  void DeleteLinker(int fd);
  void DeleteLinker(const std::string &to, int fd);
  void DeleteAllLinker();
  LinkerInfo *FindLinker(int fd, const AID &sAid, const AID &dAid);

  Connection *ExactFindLink(const std::string &to, bool remoteLink);
  Connection *FindLink(const std::string &to, bool remoteLink);
  Connection *FindLink(const std::string &to, bool remoteLink, bool exactNotRemote);

  // metrics analyze
  Connection *FindMaxLink();
  Connection *FindFastLink();
  void RefreshMetrics();

  void ExactDeleteLink(const std::string &to, bool remoteLink);
  void DeleteAllLink(std::map<std::string, Connection *> *alllinks);
  void AddLink(Connection *conn);
  void AddRemoteLink(Connection *conn);
  void DelRemoteLink(const Connection *conn);
  int GetRemoteLinkCount() const;
  void AddHttpRemoteLink(Connection *conn);
  void SetLinkPriority(const std::string &to, bool remoteLink, ConnectionPriority pri);

  // to_url=tcp@ip:port, event struct
  std::map<std::string, Connection *> links;

  // remote_url,connection
  std::map<std::string, Connection *> remoteLinks;

  // all remote connection for link recycle check
  std::map<int, Connection *> allRemoteLinks;

  // http remote connection for link recycle check
  std::map<int, Connection *> httpRemoteLinks;

  // each to_url has two fds at most, and each fd has multiple linkinfos
  std::map<int, std::set<LinkerInfo *>> linkers;

  static LinkMgr *GetLinkMgr();
  static void SetLinkMgr(LinkMgr *linkmgr);

 private:
  bool doubleLink;
  static LinkMgr *linkMgr;
  static std::mutex linkMutex;
  friend class ConnectionUtil;
  friend class IOMgr;
  friend class TCPMgr;
};

class ConnectionUtil {  // recv msg
 public:
  static void CloseConnection(Connection *conn);

  static void CheckRecvMsgType(Connection *conn);
  static int RecvKMsg(Connection *conn, IOMgr::MsgHandler msgHandler);
  static bool Parse(int fd, Connection *conn);
  static bool ParseHeader(Connection *conn, uint32_t *recvLen, int *retval);
  static void SetSocketOperate(Connection *conn);

  static int RecvMsg(Connection *conn);
  static void SocketEventHandler(int fd, uint32_t events, void *context);
  static int AddSockEventHandler(Connection *conn);
  static void NewConnEventHandler(int fd, uint32_t events, void *context);
  static int AddNewConnEventHandler(Connection *conn);
  static bool ConnEstablishedDelAdd(Connection *conn, int fd, uint32_t events, int *soError, uint32_t error);

 private:
  static void CleanUp(int fd, Connection *conn);
};  // namespace connectionUtil

};  // namespace mindspore

#endif
