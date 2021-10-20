#include "module.hpp"

ModuleIns *Module::Init() {
  auto m = new ModuleIns(this);
  return m;
}

std::vector<VARP *> ModuleIns::forward(const std::vector<VARP *> &inputs) {
    if (mod_->primitive() == OP_BLOCK) {
      if (!lock_name_) {
      for (auto m : mod_->ops()) {
        if (!name_.empty()) {
          m->set_name(name_ + "/" + m->name());
        }
      }
      lock_name_=true;
      }
      auto res = mod_->construct(inputs);
      return (res);
    }
    auto v = new VARP();
    v->params_ = inputs;
    v->modins_ = this;
    return {v};
  }