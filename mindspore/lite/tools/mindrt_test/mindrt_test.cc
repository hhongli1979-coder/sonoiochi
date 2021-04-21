#include "mindrt_test.h"
#include "mindrt/src/actor/actormgr.h"

namespace mindspore {
class KernelActor : public ActorBase {
public:
  KernelActor(std::string name, std::string next_name) : ActorBase(name) {
    send_to = AID(next_name, "");
  }
  virtual ~KernelActor() = default;
  void Launch(const AID &from, std::string &&name, std::string &&body) {
    ActorTest::GetInstance().recvNum_++;
    if (send_to.Name() == "kernel_end") {
      gettimeofday(&ActorTest::GetInstance().end_time_, nullptr);
      const uint64_t kUSecondInSecond = 1000000;
      uint64_t cost = kUSecondInSecond * static_cast<uint64_t >(ActorTest::GetInstance().end_time_.tv_sec - ActorTest::GetInstance().start_time_.tv_sec);
      cost += static_cast<uint64_t >(ActorTest::GetInstance().end_time_.tv_usec - ActorTest::GetInstance().start_time_.tv_usec);
      std::cout << "====actor test launch cost: " << cost << " us.====" << std::endl;
      std::cout << "recv actor num:" << ActorTest::GetInstance().recvNum_;
      ActorTest::GetInstance().recvNum_ = 0;
    } else {
      Send(send_to, std::move(name), std::move(body));
    }
  }
  virtual void Init() override {
    Receive("launch", &KernelActor::Launch);
    return;
  }

private:
  AID send_to;
  std::string send_url;
};

void ActorTest::Init() {
  if (init_ == true) {
    return ;
  }
  int thread_num = 4;
  std::cout << "thread_num: " << thread_num << std::endl;
  ActorMgr::GetActorMgrRef()->Initialize(thread_num);
  CreatActor();
  init_ = true;
}

void ActorTest::CreatActor() {
  int actor_num = 2;
  std::cout << "actor_num: " << actor_num << std::endl;
  for (int i = 0; i < actor_num; ++i) {
    std::string kernel_name = "kernel" + std::to_string(i);
    std::string next_kernel_name = "kernel" + std::to_string(i + 1);
    if (i == actor_num - 1) {
      next_kernel_name = "kernel_end";
    }
    ActorReference kernel_actor(new KernelActor(kernel_name, next_kernel_name));
    ActorMgr::GetActorMgrRef()->Spawn(kernel_actor);
    kernel_actors_.push_back(kernel_actor);
  }
}

void ActorTest::Launch() {
  std::string body = "launch";
  AID send_begin = AID("kernel0", "");
  gettimeofday(&start_time_, nullptr);
  kernel_actors_[0]->Send(send_begin, "launch", std::move(body));
}
}  // namespace mindspore

//int main(int argc, const char **argv) {
//  auto &test = mindspore::ActorTest::GetInstance();
//  test.Init();
//  test.Launch();
//  return 0;
//  auto ret = mindspore::Initialize("tcp://127.0.0.1:8080", "", "", "", 10);
//  std::vector<mindspore::OpDataPtr<int>> inputData;
//  auto data = std::make_shared<mindspore::OpData<int>>(opActors_[i]->GetAID(), kernels[i]->in_tensors()[j],
//  static_cast<int>(j)); inputData.emplace_back(data); std::vector<mindspore::OpDataPtr<int>> outputData; return
//  MindrtRun<int>(inputData, &outputData, nullptr, nullptr);
//}

#include <thread>
#include <unistd.h>
#include "/home/ssd/mindspore/mindspore/core/mindrt/src/actor/lockfree_queue.h"
mindspore::lock_free_queue<int> *g_queue = nullptr;
std::atomic<int> g_count[8] = {0};

void WrightRun(int id) {
  for (int i = 0; i < 10000; ++i) {
    std::unique_ptr<int> value = std::make_unique<int>(id);
    g_queue->push(std::move(value));
  }
}
void ReadRun() {
  int count = 0;
  while (count < 20000) {
    auto value = g_queue->pop();
    if (value != nullptr) {
      g_count[*value]++;
      count++;
    }
  }
}

//int main(int argc, const char **argv) {
//  g_queue = new mindspore::lock_free_queue<int>();
//
//  g_queue->push(std::move(std::make_unique<int>(0)));
//  g_queue->push(std::move(std::make_unique<int>(1)));
//  auto value = g_queue->pop();
//  int res = *value;
//  return 0;
//}
int main(int argc, const char **argv) {
  g_queue = new mindspore::lock_free_queue<int>();
  std::list<std::unique_ptr<std::thread>> workers;

  for (int i = 0; i < 8; ++i) {
    std::unique_ptr<std::thread> worker(new (std::nothrow) std::thread(&WrightRun, i));
    workers.push_back(std::move(worker));
  }
//  ReadRun();
//  for (int j = 0; j < 4; ++j) {
//    std::unique_ptr<std::thread> worker(new (std::nothrow) std::thread(&ReadRun));
//    workers.push_back(std::move(worker));
//  }
  for (auto it = workers.begin(); it != workers.end(); ++it) {
    std::unique_ptr<std::thread> &worker = *it;
    if (worker->joinable()) {
      worker->join();
    }
  }
  workers.clear();
//  while(g_queue->GetMsgCount() > 0) {
//    auto value = g_queue->pop();
//    if (value != nullptr) {
//      g_count[*value]++;
//    }
//  }
  for (int j = 0; j < 4; ++j) {
    std::unique_ptr<std::thread> worker(new (std::nothrow) std::thread(&ReadRun));
    workers.push_back(std::move(worker));
  }
  for (auto it = workers.begin(); it != workers.end(); ++it) {
    std::unique_ptr<std::thread> &worker = *it;
    if (worker->joinable()) {
      worker->join();
    }
  }
  workers.clear();
  for (int k = 0; k < 8; ++k) {
    std::cout << "count" << k << ": " << g_count[k] << std::endl;
  }
}
