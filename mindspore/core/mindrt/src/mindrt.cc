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

#include <cstdlib>
#include <atomic>
#include "src/actor/actormgr.h"
#include "src/actor/iomgr.h"
#include "include/mindrt.hpp"
#include "include/mindrt.h"
#ifdef USE_FUSE_CAL
#include "timer/timertools.h"
#include "tcp/tcpmgr.h"
#include "actor/sysmgr_actor.h"
#ifdef HTTP_ENABLED
#include "httpd/http_iomgr.h"
#include "httpd/http_client.h"
#endif
#ifdef SSL_ENABLED
#include "ssl/openssl_wrapper.h"
#endif
#endif

extern "C" {
int MindrtInitializeC(const struct MindrtConfig *config) {
  if (config == nullptr) {
    return -1;
  }

  if (config->threadCount == 0) {
    return -1;
  }

  if (config->httpKmsgFlag != 0 && config->httpKmsgFlag != 1) {
    return -1;
  }
  mindspore::SetHttpKmsgFlag(config->httpKmsgFlag);

  return mindspore::Initialize(std::string(config->tcpUrl), std::string(config->tcpUrlAdv), std::string(config->udpUrl),
                               std::string(config->udpUrlAdv), config->threadCount);
}

void MindrtFinalizeC() { mindspore::Finalize(); }
}

namespace mindspore {

namespace local {

static MindrtAddress *g_mindrtAddress = new (std::nothrow) MindrtAddress();
static std::atomic_bool g_finalizeMindrtStatus(false);

}  // namespace local

const MindrtAddress &GetMindrtAddress() {
  MINDRT_OOM_EXIT(local::g_mindrtAddress);
  return *local::g_mindrtAddress;
}

class MindrtExit {
 public:
  MindrtExit() { MS_LOG(DEBUG) << "trace: enter MindrtExit()---------"; }
  ~MindrtExit() {
    MS_LOG(DEBUG) << "trace: enter ~MindrtExit()---------";
    mindspore::Finalize();
  }
};

#ifdef USE_FUSE_CAL
// bool SetServerIo(std::shared_ptr<mindspore::IOMgr> &io, const std::string &advertise_url, const std::string
// &protocol,
//                 const std::string &url) {
//  std::string advertise_url_address;
//  if (protocol == "tcp") {
//    size_t index = advertise_url.find(URL_PROTOCOL_IP_SEPARATOR);
//    if (index != std::string::npos) {
//      advertise_url_address = advertise_url.substr(index + sizeof(URL_PROTOCOL_IP_SEPARATOR) - 1);
//    }
//    if (local::g_mindrtAddress == nullptr) {
//      return false;
//    }
//    local::g_mindrtAddress->scheme = protocol;
//    local::g_mindrtAddress->ip = AID("test@" + advertise_url_address).GetIp();
//    local::g_mindrtAddress->port = AID("test@" + advertise_url_address).GetPort();
// #ifdef HTTP_ENABLED
//    mindspore::HttpIOMgr::EnableHttp();
// #endif
//    io.reset(new (std::nothrow) mindspore::TCPMgr());
//    if (io == nullptr) {
//      return false;
//    }
//  } else {
//    return false;
//  }
//  return true;
//}

int StartServer(const std::string &url, const std::string &adv_url, IOMgr::MsgHandler handler) {
  std::string protocol = "tcp";
  std::shared_ptr<mindspore::IOMgr> io = nullptr;
  std::string advertise_url = adv_url;
  if (!AID("test@" + url).OK()) {
    return MINDRT_ERROR;
  }
  if (advertise_url.empty()) {
    advertise_url = url;
  }
  if (!AID("test@" + url).OK()) {
    return MINDRT_ERROR;
  }
  size_t index = url.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index != std::string::npos) {
    protocol = url.substr(0, index);
  }
  std::shared_ptr<mindspore::IOMgr> io_mgr_ref = ActorMgr::GetIOMgrRef(protocol);
  if (io_mgr_ref != nullptr) {
    return MINDRT_OK;
  }
  //  if (!SetServerIo(io, advertise_url, protocol, url)) {
  //    return MINDRT_ERROR;
  //  }
  bool init_ok = io->Init();
  if (!init_ok) {
    return MINDRT_ERROR;
  }
  io->RegisterMsgHandle(handler);
  ActorMgr::GetActorMgrRef()->AddUrl(protocol, advertise_url);
  ActorMgr::GetActorMgrRef()->AddIOMgr(protocol, io);
  init_ok = io->StartIOServer(url, advertise_url);
  if (!init_ok) {
    return MINDRT_ERROR;
  }
  MS_LOG(DEBUG) << "StartServerIo success---------";
  return MINDRT_OK;
}
#endif

int InitializeImp(const std::string &tcpUrl, const std::string &tcpUrlAdv, const std::string &udpUrl,
                  const std::string &udpUrlAdv, int threadCount) {
  MS_LOG(DEBUG) << "mindrt starts ......";
#ifdef USE_FUSE_CAL
  signal(SIGPIPE, SIG_IGN);
#ifdef SSL_ENABLED
  bool ssl_initialzed = mindspore::openssl::SslInit();
  if (!ssl_initialzed) {
    return MINDRT_ERROR;
  }
#endif
  if (!TimerTools::Initialize()) {
    return MINDRT_ERROR;
  }
#endif
  ActorMgr::GetActorMgrRef()->Initialize();
#ifdef USE_FUSE_CAL
#ifdef HTTP_ENABLED
  if (!mindspore::http::HttpClient::GetInstance()->Initialize()) {
    return MINDRT_ERROR;
  }
#endif
  if (!tcpUrl.empty()) {
    auto result = StartServer(tcpUrl, tcpUrlAdv, &ActorMgr::Receive);
    if (result != MINDRT_OK) {
      return result;
    }
  }
#endif

  MS_LOG(DEBUG) << "mindrt has started.";
  return MINDRT_OK;
}

int Initialize(const std::string &tcpUrl, const std::string &tcpUrlAdv, const std::string &udpUrl,
               const std::string &udpUrlAdv, int threadCount) {
  /* support repeat initialize  */
  int result = InitializeImp(tcpUrl, tcpUrlAdv, udpUrl, udpUrlAdv, threadCount);
  static MindrtExit mindrtExit;

  return result;
}

AID Spawn(ActorReference actor, bool sharedThread, bool start) {
  if (actor == nullptr) {
    MS_LOG(DEBUG) << "Actor is nullptr.";
    MINDRT_EXIT("Actor is nullptr.");
  }

  if (local::g_finalizeMindrtStatus.load() == true) {
    return actor->GetAID();
  } else {
    return ActorMgr::GetActorMgrRef()->Spawn(actor, sharedThread, start);
  }
}
void SetActorStatus(const AID &actor, bool start) { ActorMgr::GetActorMgrRef()->SetActorStatus(actor, start); }

void Await(const ActorReference &actor) { ActorMgr::GetActorMgrRef()->Wait(actor->GetAID()); }

void Await(const AID &actor) { ActorMgr::GetActorMgrRef()->Wait(actor); }

// brief get actor with aid
ActorBase *GetActor(const AID &actor) { return ActorMgr::GetActorMgrRef()->GetActor(actor); }

void Terminate(const AID &actor) { ActorMgr::GetActorMgrRef()->Terminate(actor); }

void TerminateAll() { mindspore::ActorMgr::GetActorMgrRef()->TerminateAll(); }

void Finalize() {
  bool inite = false;
  if (local::g_finalizeMindrtStatus.compare_exchange_strong(inite, true) == false) {
    MS_LOG(DEBUG) << "mindrt has been Finalized.";
    return;
  }

  MS_LOG(DEBUG) << "mindrt starts to finalize.";
  mindspore::ActorMgr::GetActorMgrRef()->Finalize();

  MS_LOG(DEBUG) << "mindrt has been finalized.";
  // flush the log in cache to disk before exiting.
  FlushHLogCache();
}

void SetDelegate(const std::string &delegate) { mindspore::ActorMgr::GetActorMgrRef()->SetDelegate(delegate); }

static int g_mindrtLogPid = 1;
void SetLogPID(int pid) {
  MS_LOG(DEBUG) << "Set Mindrt log PID:" << pid;
  g_mindrtLogPid = pid;
}
int GetLogPID() { return g_mindrtLogPid; }

static int g_httpKmsgEnable = -1;
void SetHttpKmsgFlag(int flag) {
  MS_LOG(DEBUG) << "Set Mindrt http message format:" << flag;
  g_httpKmsgEnable = flag;
}

int GetHttpKmsgFlag() { return g_httpKmsgEnable; }

}  // namespace mindspore
