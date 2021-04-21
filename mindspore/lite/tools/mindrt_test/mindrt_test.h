#ifndef LITE_MINDRT_TEST_H
#define LITE_MINDRT_TEST_H

#include "mindrt/include/actor/actor.h"
#include "actor/op_actor.h"
#include "src/mindrt_executor.h"
#include <sys/time.h>

namespace mindspore {
class ActorTest {
public:
    ~ActorTest() = default;
    void Init();
    void Launch();
    void Finalize() {}
    long recvNum_{0};
    struct timeval start_time_;
    struct timeval end_time_;

    static ActorTest &GetInstance() {
      static ActorTest instance;
      return instance;
    }

private:
    ActorTest() = default;
    ActorTest(const ActorTest &) = delete;
    ActorTest &operator=(const ActorTest &) = delete;
    bool init_{false};
    void CreatActor();
    std::vector<ActorReference> kernel_actors_;
};
}  // namespace mindspore

#endif //LITE_MINDRT_TEST_H
