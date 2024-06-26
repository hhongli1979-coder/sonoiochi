#include "mindrt_util.h"
#include <atomic>

namespace mindspore {
int64_t GenerateActorId() {
  // actor_id used for generation of default AID actor id, starts from UINT32_MAX.
  static std::atomic<int64_t> actor_id = UINT32_MAX;
  return actor_id.fetch_add(1);
}

int64_t GenerateAutoIncrementId() {
  // auto_increment_id used for generation of default AID actor id, starts from UINT32_MAX.
  static std::atomic<int64_t> auto_increment_id = 0;
  return auto_increment_id.fetch_add(1);
}
}  // namespace mindspore