#include <vector>
#include <string>
#include "varp.hpp"

enum OPS { OP_INPUT, OP_BLOCK, OP_CONV, OP_RELU, OP_LINEAR };

#define REG(_name)        \
  { \
  const std::string _qoute = #_name; \
  const std::string _nn = this->name().empty()?_qoute:this->name() +"/" + _qoute; \
  _name->set_name(_nn); \
  add_ops(_name); \
  }

class ModuleIns;

class Module {
 public:
  Module() {}
  Module(std::string name): name_(name) {}
  ModuleIns *Init();
  int primitive() { return primitive_; }
  void set_primitive(int primitive) { primitive_ = primitive; }
  void add_ops(ModuleIns *m) { ops_.push_back(m); }
  std::string name() {return name_;}
  std::vector<ModuleIns *> ops() { return ops_; }
  virtual std::vector<VARP *> construct(const std::vector<VARP *> &inputs) {
    std::vector<VARP *> v;
    return {v};
  }

 private:
  int primitive_;
  std::string name_;
  std::vector<ModuleIns *> ops_;
};

class ModuleIns {
 public:
  ModuleIns(Module *m) : mod_(m) {}

  VARP *create() {
    auto v = new VARP();
    v->modins_ = this;
    return v;
  }
  virtual std::vector<VARP *> forward(const std::vector<VARP *> &inputs);
  void set_name(std::string name) { name_ = name; }
  std::string name() { return name_; }

 private:
  Module *mod_ = nullptr;
  std::string name_;
  bool lock_name_ = false;
};
