#include "cache.h"
#include "pipeline/jit/ps/pipeline.h"

namespace mindspore {
namespace jit {
namespace graph {

bool OptOption::operator==(const OptOption& obj) const {
  if (obj.target_ == this->target_) {
    return true;
  } else {
    return false;
  }
}

OptOption::OptOption(PyCodeObject *code) {
  target_ = code;
}

OptOption::OptOption(void *ptr) { target_ = ptr; }

std::shared_ptr<OptOption> OptOption::CreateOptionByCode(PyCodeObject *code) {
  OptOptionPtr ret(new OptOption(code));
  return ret;
}

std::shared_ptr<OptOption> OptOption::CreateOptionByPoint(void *ptr) {
  OptOptionPtr ret(new OptOption(ptr));
  return ret;
}

OptCode::OptCode() : phase_(""), cFunc_(nullptr), rFunc_(nullptr), pFunc_(NULL) { guard_ = std::make_shared<OptGuard>(); }

OptCode::~OptCode() {
  if (rFunc_ != nullptr) {
    rFunc_();
  }
}

void OptCode::SetPhase(std::string phase) { phase_ = phase; }

void OptCode::SetNativeFunc(NativeFunc cFunc, ReleaseFunc rFunc) {
  cFunc_ = cFunc;
  rFunc_ = rFunc;
}

NativeFunc OptCode::GetNativeFunc() { return cFunc_; }

void OptCode::SetPythonCallable(PyObject *pFunc) {
  if (pFunc != NULL && (PyCallable_Check(pFunc) || PyCode_Check(pFunc))) {
    pFunc_ = pFunc;
  } else {
    pFunc_ = NULL;
  }
}

PyObject *OptCode::GetPythonCallable() { return pFunc_; }

void OptCode::SetGuard(OptGuardPtr guard) { guard_ = guard; }

OptGuardPtr OptCode::GetGuard() { return guard_; }

void OptCode::SetOption(OptOptionPtr option) {
  option_ = option;
}

OptOptionPtr OptCode::GetOption() {
  return option_;
}

OptCodePtr OptCodeHub::AddOptTarget(OptOptionPtr option) {
  OptCodePtr ret;
  for (auto &item : codeMap_) {
    if (*(item.first.get()) == *(option.get())) {
      ret = std::make_shared<OptCode>();
      item.second.push_back(ret);
      return ret;
    }
  }
  ret = std::make_shared<OptCode>();
  codeMap_[option].push_back(ret);
  ret->SetOption(option);
  return ret;
}

OptCodeSet OptCodeHub::GetOptTarget(OptOptionPtr option) {
  for (auto &item : codeMap_) {
    if (*(item.first.get()) == *(option.get())) {
      return item.second;
    }
  }
  return {};
}

void OptCodeHub::DelOptTarget(OptOptionPtr option, OptCodePtr code) {
  for (auto &item : codeMap_) {
    if (*(item.first.get()) == *(option.get())) {
      auto it = std::find(item.second.begin(), item.second.end(), code);
      if (it != item.second.end()) {
        item.second.erase(it);
      }
      if (item.second.size() == 0) {
        codeMap_.erase(item.first);
      }
      break;
    }
  }
}

} // graph
} // jit
} // mindspore
