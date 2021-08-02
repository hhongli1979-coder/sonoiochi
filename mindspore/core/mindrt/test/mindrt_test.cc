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

#include <unistd.h>
#include <chrono>
#include <ctime>
#include <csignal>
#include "actor/actor.h"
#include "actor/actormgr.h"
#include "actor/log.h"
#include "async/async.h"
#include "async/asyncafter.h"
#include "async/flag_parser_fuse_impl.h"
#include "mindrt/include/mindrt.hpp"
#include "actor/sysmgr_actor.h"

static inline uint64_t get_time_us(void) {
  uint64_t retval = 0;
  struct timespec ts = {0, 0};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  retval = ts.tv_sec * 1000000;  // USECS_IN_SEC *NSECS_IN_USEC;
  retval += ts.tv_nsec / 1000;
  return retval;
}

class MyFlagParser : public mindspore::flag::FlagParser {
 public:
  MyFlagParser() {
    AddFlag(&MyFlagParser::type, "type", "client or server", "server");
    AddFlag(&MyFlagParser::serverUrl, "serverUrl", "Set server url", std::string());
    AddFlag(&MyFlagParser::serverActorNum, "serverActorNum", "Set server actor num", 1);
    AddFlag(&MyFlagParser::clientUrl, "clientUrl", "Set client url", std::string());
    AddFlag(&MyFlagParser::clientActorNum, "clientActorNum", "Set client actor num", 1);
    AddFlag(&MyFlagParser::sendCount, "sendCount", "Set sendCount for each client actor", 10000);
    AddFlag(&MyFlagParser::concurrency, "concurrency", "Set concurrency for each client actor", 250);
    AddFlag(&MyFlagParser::msgSize, "msgSize", "Set msgSize", 4096);
    AddFlag(&MyFlagParser::zExample, "zExample",
            "for example:\n"
            " ./throughput_performance --type=\"server\" --serverUrl=\"tcp://127.0.0.1:8080\" &\n"
            " ./throughput_performance --type=\"client\" "
            "--clientUrl=\"tcp://127.0.0.1:8081\" --serverUrl=\"tcp://127.0.0.1:8080\"\n ");
  }

  std::string type{};
  std::string clientUrl{};
  int64_t clientActorNum{};
  std::string serverUrl{};
  int64_t serverActorNum{};
  int64_t sendCount{};
  int64_t concurrency{};
  int64_t msgSize{};
  std::string zExample{};
};

class ClientActor : public mindspore::ActorBase {
 public:
  ClientActor(const std::string &name, const std::string &servername, const MyFlagParser &flags)
      : ActorBase(name),
        serverUrl(flags.serverUrl),
        sendCount(flags.sendCount),
        concurrency(flags.concurrency),
        msgSize(flags.msgSize),
        sendNum(0),
        recvNum(0) {
    server = mindspore::AID(servername, serverUrl);
  }
  void pong(const mindspore::AID &from, std::string &&name, std::string &&body) {
    // MS_LOG(INFO) << GetAID() << ",recvNum: " << recvNum << ",sendNum: " << sendNum << ",sendCount: " <<
    // sendCount;

    recvNum++;
    if (recvNum >= sendCount) {
      endTime = get_time_us();
      //      ProfilerStop();
      MS_LOG(INFO) << GetAID() << ",msgSize:" << msgSize << ",concurrency: " << concurrency
                   << ",sendCount: " << sendCount << ",tps: " << sendCount * 1000000 / (endTime - startTime);
      // this->Terminate();
    }
    if (sendNum < sendCount) {
      std::string data = std::string(msgSize, '1');
      Send(server, "ping", std::move(data));
      sendNum++;
    }
  }

  void run(const mindspore::AID &from, std::string &&name, std::string &&body) {
    MS_LOG(INFO) << GetAID() << " running";
    Link(server);

    startTime = get_time_us();
    while (sendNum < concurrency) {
      Send(server, "ping", std::move(body));
      sendNum++;
    }
  }

  void DebugRecvNum() {
    MS_LOG(INFO) << GetAID() << ",recvNum: " << recvNum << ",sendNum: " << sendNum << ",sendCount: " << sendCount;

    AsyncAfter(1000, GetAID(), &ClientActor::DebugRecvNum);
  }

  void Init() override {
    // Receive("ping", &ClientActor::ping);
    Receive("pong", &ClientActor::pong);
    Receive("run", &ClientActor::run);
    // AsyncAfter(1000, GetAID(), &ClientActor::DebugRecvNum);
    return;
  }
  int64_t count = 0;

 private:
  mindspore::AID server{};
  uint64_t startTime{};
  uint64_t endTime{};
  std::string serverUrl{};
  int64_t sendCount{};
  int64_t concurrency{};
  int64_t msgSize{};
  int64_t sendNum{};
  int64_t recvNum{};
};

class ServerActor : public mindspore::ActorBase {
 public:
  explicit ServerActor(const std::string &name) : ActorBase(name), sendNum(0), recvNum(0) {}

  void DebugRecvNum() {
    MS_LOG(INFO) << GetAID() << ",recvNum: " << recvNum;

    AsyncAfter(1000, GetAID(), &ServerActor::DebugRecvNum);
  }

  void ping(const mindspore::AID &from, std::string &&name, std::string &&body) {
    recvNum++;
    std::string data = "ok";
    Send(from, "pong", std::move(data));
  }

  void shakeHands(const mindspore::AID &from, std::string &&name, std::string &&body) {
    Send(from, "shakeHands", std::move(body));
  }

  void Init() override {
    // Receive("ping", &ClientActor::ping);
    Receive("ping", &ServerActor::ping);
    Receive("shakeHands", &ServerActor::shakeHands);
    // AsyncAfter(1000, GetAID(), &ServerActor::DebugRecvNum);
    return;
  }
  int64_t count{0};

 private:
  int64_t sendNum{};
  int64_t recvNum{};
};

class MainActor : public mindspore::ActorBase {
 public:
  MainActor(const std::string &name, const std::string &servername, const MyFlagParser &flags)
      : ActorBase(name),
        serverIsReady(false),
        clientUrl(flags.clientUrl),
        clientActorNum(flags.clientActorNum),
        serverUrl(flags.serverUrl),
        msgSize(flags.msgSize) {
    server = mindspore::AID(servername, serverUrl);
  }

  void CheckServer() {
    if (!serverIsReady) {
      std::string body = "shakeHands";
      Send(server, "shakeHands", std::move(body));
      AsyncAfter(1000, GetAID(), &MainActor::CheckServer);
    }
  }

  void shakeHands(const mindspore::AID &from, std::string &&name, std::string &&body) {
    serverIsReady = true;
    int i;
    MS_LOG(INFO) << "server " << from << " is ready";
    for (i = 0; i < clientActorNum; i++) {
      body = std::string(msgSize, '1');
      std::string clientname = "client" + std::to_string(i);
      mindspore::AID client = mindspore::AID(clientname, clientUrl);
      MS_LOG(INFO) << "send run,client: " << client;
      Send(client, "run", std::move(body));
    }
  }

  void Init() override {
    Receive("shakeHands", &MainActor::shakeHands);
    AsyncAfter(1000, GetAID(), &MainActor::CheckServer);
    return;
  }
  uint64_t count{0};

 private:
  mindspore::AID server{};
  bool serverIsReady{};
  uint64_t startTime{};
  uint64_t endTime{};
  std::string clientUrl{};
  int64_t clientActorNum{};
  std::string serverUrl{};
  int64_t msgSize{};
};

int main(int argc, char **argv) {
  signal(SIGPIPE, SIG_IGN);
  MyFlagParser flags;
  flags.ParseFlags(argc, argv);

  if (flags.help) {
    std::cout << flags.Usage() << std::endl;
    // MS_LOG(INFO) << flags.Usage();
    return 0;
  }

  if (flags.type == "" || flags.type.empty()) {
    std::cout << flags.Usage() << std::endl;
    // MS_LOG(INFO) << flags.Usage();
    return 0;
  }

  if (flags.type == "server" && flags.serverUrl == "") {
    std::cout << flags.Usage() << std::endl;
    return 0;
  }

  if (flags.type == "client" && (flags.clientUrl == "" || flags.serverUrl == "")) {
    std::cout << flags.Usage() << std::endl;
    return 0;
  }
  mindspore::ActorThreadPool *sys_actor_thread_pool =
    mindspore::ActorThreadPool::CreateThreadPool(mindspore::SYSMGR_DEFAULT_THREAD_NUM);
  std::shared_ptr<mindspore::SysMgrActor> sys_actor =
    std::make_shared<mindspore::SysMgrActor>(mindspore::SYSMGR_ACTOR_NAME, mindspore::SYSMGR_TIMER_DURATION);
  sys_actor->set_thread_pool(sys_actor_thread_pool);
  mindspore::Spawn(sys_actor);
  mindspore::ActorThreadPool *system_thread_pool = sys_actor->get_thread_pool();
  if (flags.type == "client") {
    // ProfilerStart("my.prof");
    mindspore::Initialize(flags.clientUrl);
    std::vector<mindspore::ActorReference> clients;
    int i;
    for (i = 0; i < flags.clientActorNum; i++) {
      std::string clientname = "client" + std::to_string(i);
      std::string servername = "server" + std::to_string(i % flags.serverActorNum);
      mindspore::ActorReference clientActor1(new ClientActor(clientname, servername, flags));
      clientActor1->set_thread_pool(system_thread_pool);
      mindspore::Spawn(clientActor1);
      clients.push_back(clientActor1);
    }
    sleep(1);
    std::string servername = "server" + std::to_string(flags.serverActorNum - 1);
    mindspore::ActorReference mainActor(new MainActor("main", servername, flags));
    mainActor->set_thread_pool(system_thread_pool);
    mindspore::Spawn(mainActor);

    mindspore::Await(mindspore::AID("main"));
  } else {
    mindspore::Initialize(flags.serverUrl);
    std::vector<mindspore::ActorReference> servers;
    int i;
    for (i = 0; i < flags.serverActorNum; i++) {
      std::string servername = "server" + std::to_string(i);
      mindspore::ActorReference serverActor(new ServerActor(servername));
      serverActor->set_thread_pool(system_thread_pool);
      mindspore::Spawn(serverActor);
      servers.push_back(serverActor);
    }
    mindspore::Await(mindspore::AID("server0"));
  }

  mindspore::Finalize();
  MS_LOG(INFO) << "The game is over!!!!!!!!! ";
  return 1;
}
