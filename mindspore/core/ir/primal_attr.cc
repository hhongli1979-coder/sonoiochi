#include "ir/anf.h"

namespace mindspore {

PrimalAttrManager &PrimalAttrManager::GetInstance() noexcept {
  static PrimalAttrManager instance;
  return instance;
}

}