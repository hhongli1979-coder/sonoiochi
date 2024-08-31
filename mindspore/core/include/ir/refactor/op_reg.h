//
// Created by jojo on 24-8-28.
//

#ifndef MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_OP_REG_H_
#define MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_OP_REG_H_

#include <map>
#include <functional>
#include "mindspore/core/include/ir/refactor/ms_tensor.h"
#include "mindspore/core/include/utils/ms_context.h"
#include "mindspore/core/include/mindapi/base/macros.h"

namespace mindspore {
namespace ops {
enum DispatchKey : int {
  kCPU,
  kGPU,
  kAscend,
};

std::map<std::string, DispatchKey> StrToKey =
    {{kCPUDevice, DispatchKey::kCPU}, {kGPUDevice, DispatchKey::kGPU}, {kAscendDevice, DispatchKey::kAscend}};

/////////////////////////////////////////////
/////// Auto Generate Register Functions ////
/////////////////////////////////////////////

class MS_CORE_API AddOp {
 public:
  using CallFunc = std::function<tensor::MsTensor(const tensor::MsTensor &, const tensor::MsTensor &)>;
  static DispatchKey GetDispatchKey() {
    auto device = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    return StrToKey[device];
  }

  inline static CallFunc GetCallFun(DispatchKey key) {
    auto iter = call_funcs_.find(key);
    if (iter == call_funcs_.end()) {
      MS_LOG(EXCEPTION) << "Not found key " << key << " for Add";
    }
    return iter->second;
  }

  inline static void RegCallFunc(DispatchKey key, CallFunc &&func) {
    call_funcs_[key] = std::move(func);
  }

  inline static std::map<DispatchKey, CallFunc> call_funcs_;
};
}
}
#endif //MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_OP_REG_H_
