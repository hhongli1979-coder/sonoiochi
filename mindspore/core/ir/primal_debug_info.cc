#include "ir/primal_debug_info.h"

namespace mindspore {

PrimalDebugInfoManager &PrimalDebugInfoManager::GetInstance() noexcept {
  static PrimalDebugInfoManager instance{};
  return instance;
}

}