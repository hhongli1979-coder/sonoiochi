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

#include <atomic>
#include <iostream>
#include <string>
#include <thread>
#include <gtest/gtest.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <dirent.h>

#define private public

#include "actor/iomgr.h"
#include "async/async.h"
#include "distributed/rpc/tcp/tcp_comm.h"

#include "common/common_test.h"

namespace mindspore {
namespace distributed {
namespace rpc {
using namespace std;
int g_recv_num = 0;
int g_exit_msg_num = 0;

TCPComm *m_io = nullptr;
std::atomic<int> m_sendNum(0);
std::string m_recvBody;
std::string m_localIP = "127.0.0.1";
bool m_notRemote = false;

string localurl1;
string localurl2;
string remoteurl1;
string remoteurl2;

void msgHandle(std::unique_ptr<MessageBase> &&msg) {
  if (msg->GetType() == MessageBase::Type::KEXIT) {
    cout << "TCPTest]recv exit msg name" << msg->name << " , from: " << msg->from << " , to: " << msg->to << endl;
    g_exit_msg_num++;
  } else {
    m_recvBody = msg->body;
    g_recv_num++;
    cout << "TCPTest]recv msg, name: " << msg->name << " , from: " << msg->from << " , to: " << msg->to
         << " recv num: " << g_recv_num << endl;
  }
}

class TCPTest : public UT::Common {
 public:
  static void SendMsg(string &_localUrl, string &_remoteUrl, int msgsize, bool remoteLink = false, string body = "");

 protected:
  char *args1[4];
  char *args2[4];
  char *testServerPath;
  pid_t pid1;
  pid_t pid2;

  pid_t pids[100];

  void SetUp() {
    char *localpEnv = getenv("LITEBUS_IP");
    if (localpEnv != nullptr) {
      m_localIP = std::string(localpEnv);
    }

    char *locaNotRemoteEnv = getenv("LITEBUS_SEND_ON_REMOTE");
    if (locaNotRemoteEnv != nullptr) {
      m_notRemote = (std::string(locaNotRemoteEnv) == "true") ? true : false;
    }

    pid1 = 0;
    pid2 = 0;
    pids[100] = {0};
    memset(&pids, 0, 100 * sizeof(pid_t));
    g_recv_num = 0;
    g_exit_msg_num = 0;
    m_sendNum = 0;

    testServerPath = (char *)"./testTcpServer";
    args1[0] = (char *)testServerPath;

    // local url
    localurl1 = string("tcp://" + m_localIP + ":2224");
    args1[1] = (char *)localurl1.data();

    // remote url
    remoteurl1 = string("tcp://" + m_localIP + ":2225");
    args1[2] = (char *)remoteurl1.data();
    args1[3] = (char *)nullptr;

    args2[0] = (char *)testServerPath;
    localurl2 = string("tcp://" + m_localIP + ":2225");
    args2[1] = (char *)localurl2.data();
    remoteurl2 = string("tcp://" + m_localIP + ":2223");
    args2[2] = (char *)remoteurl2.data();
    args2[3] = (char *)nullptr;

    m_io = new TCPComm();
    m_io->Initialize();
    m_io->SetMessageHandler(msgHandle);
    m_io->StartServerSocket("tcp://" + m_localIP + ":2225", "tcp://" + m_localIP + ":2225");
  }

  void TearDown() {
    shutdownTcpServer(pid1);
    shutdownTcpServer(pid2);
    pid1 = 0;
    pid2 = 0;
    int i = 0;
    for (i = 0; i < 100; i++) {
      shutdownTcpServer(pids[i]);
      pids[i] = 0;
    }
    g_recv_num = 0;
    g_exit_msg_num = 0;
    m_sendNum = 0;
    m_io->Finalize();
    delete m_io;
    m_io = nullptr;
  }

  bool CheckRecvNum(int expectedRecvNum, int _timeout);
  bool CheckExitNum(int expectedExitNum, int _timeout);
  pid_t startTcpServer(char **args);
  void shutdownTcpServer(pid_t pid);
  void KillTcpServer(pid_t pid);

  void Link(string &_localUrl, string &_remoteUrl);
  void Reconnect(string &_localUrl, string &_remoteUrl);
  void Unlink(string &_remoteUrl);
};

// listening local url and sending msg to remote url,if start succ.
pid_t TCPTest::startTcpServer(char **args) {
  pid_t pid = fork();
  if (pid == 0) {
    return -1;
  } else {
    return pid;
  }
}
void TCPTest::shutdownTcpServer(pid_t pid) {
  if (pid > 1) {
    kill(pid, SIGALRM);
    int status;
    waitpid(pid, &status, 0);
  }
}

void TCPTest::KillTcpServer(pid_t pid) {
  if (pid > 1) {
    kill(pid, SIGKILL);
    int status;
    waitpid(pid, &status, 0);
  }
}

void TCPTest::SendMsg(string &_localUrl, string &_remoteUrl, int msgsize, bool remoteLink, string body) {
  AID from("testserver", _localUrl);
  AID to("testserver", _remoteUrl);

  std::unique_ptr<MessageBase> message(new MessageBase());
  string data(msgsize, 'A');
  message->name = "testname";
  message->from = from;
  message->to = to;
  message->body = data;
  if (body != "") {
    message->body = body;
  }

  if (m_notRemote) {
    m_io->Send(std::move(message), remoteLink, true);
  } else {
    m_io->Send(std::move(message), remoteLink);
  }
}

void TCPTest::Link(string &_localUrl, string &_remoteUrl) {
  AID from("testserver", _localUrl);
  AID to("testserver", _remoteUrl);
  m_io->Link(from, to);
}

void TCPTest::Reconnect(string &_localUrl, string &_remoteUrl) {
  AID from("testserver", _localUrl);
  AID to("testserver", _remoteUrl);
  m_io->Reconnect(from, to);
}

void TCPTest::Unlink(string &_remoteUrl) {
  AID to("testserver", _remoteUrl);
  m_io->UnLink(to);
}
//_timeout: s
bool TCPTest::CheckRecvNum(int expectedRecvNum, int _timeout) {
  int timeout = _timeout * 1000 * 1000;  // us
  int usleepCount = 100000;              // 100ms

  while (timeout) {
    usleep(usleepCount);
    if (g_recv_num >= expectedRecvNum) {
      return true;
    }
    timeout = timeout - usleepCount;
  }
  return false;
}

bool TCPTest::CheckExitNum(int expectedExitNum, int _timeout) {
  int timeout = _timeout * 1000 * 1000;
  int usleepCount = 100000;

  while (timeout) {
    usleep(usleepCount);
    if (g_exit_msg_num >= expectedExitNum) {
      return true;
    }
    timeout = timeout - usleepCount;
  }

  return false;
}

TEST_F(TCPTest, StartServerFail) {
  std::unique_ptr<TCPComm> io(new TCPComm());
  io->Initialize();

  bool ret = io->StartServerSocket("tcp://0:2225", "tcp://0:2225");
  ASSERT_FALSE(ret);

  ret = io->StartServerSocket("tcp://" + m_localIP + ":2225", "tcp://" + m_localIP + ":2225");
  io->Finalize();
  ASSERT_FALSE(ret);
}

TEST_F(TCPTest, StartServer2) {
  std::unique_ptr<TCPComm> io(new TCPComm());
  io->Initialize();
  io->SetMessageHandler(msgHandle);
  bool ret = io->StartServerSocket("tcp://" + m_localIP + ":2225", "tcp://" + m_localIP + ":2225");
  ASSERT_FALSE(ret);
  ret = io->StartServerSocket("tcp://" + m_localIP + ":2224", "tcp://" + m_localIP + ":2224");
  io->Finalize();
  ASSERT_TRUE(ret);
}

// server -> client -> server -> client
TEST_F(TCPTest, send1Msg) {
  g_recv_num = 0;
  pid1 = startTcpServer(args2);
  bool ret = CheckRecvNum(1, 5);
  ASSERT_FALSE(ret);

  string from = "tcp://" + m_localIP + ":2223";
  string to = "tcp://" + m_localIP + ":2225";
  SendMsg(from, to, 100);

  ret = CheckRecvNum(1, 5);
  ASSERT_TRUE(ret);

  Unlink(to);
  shutdownTcpServer(pid1);
  pid1 = 0;
}

TEST_F(TCPTest, sendInvalidMsg) {
  g_recv_num = 0;
  pid1 = startTcpServer(args2);
  bool ret = CheckRecvNum(1, 5);
  ASSERT_FALSE(ret);

  string from = "tcp://" + m_localIP + ":2223";
  string to = "tcp://" + m_localIP + ":2225";
  SendMsg(from, to, 1024 * 1024 * 100 + 1);
  ret = CheckRecvNum(1, 5);
  ASSERT_FALSE(ret);

  Unlink(to);
  shutdownTcpServer(pid1);
  pid1 = 0;
}
}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore
