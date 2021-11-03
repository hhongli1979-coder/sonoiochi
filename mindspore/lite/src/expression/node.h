#include <vector>
#include <string>
#include <iostream>
#include "params.hpp"
#include "expr.hpp"


#ifndef __NODE_HPP__
#define __NODE_HPP__


enum OPS { OP_INPUT, OP_BLOCK, OP_CONV, OP_RELU, OP_DENSE, OP_ADD, OP_SOFTMAXCE};

#define REG(_name)                                                              \
  _name->set_name(this->name().empty() ? #_name : this->name() + "/" + #_name); \
  ops_.push_back(_name);                                                        \
  _name->RenameOps(_name->name());


class Node {
 public:
  Node(std::string name);
  Node() {};
  EXPR * create(std::string name) {
    auto v = new EXPR;
    v->node_ = this;
    name_ = name;
    return v;
  }
  void RenameOps(std::string name);
  void set_primitive(int primitive) { primitive_ = primitive; }
  int primitive() {return primitive_;}
  virtual std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs);
  std::string name() { return name_; }
  void set_name(std::string name) { name_ = name; }
  std::vector<Node *> ops_;
  Node *add_;
  size_t Load(std::string file_name, size_t offset = 0);
  // Params weight_;
  virtual Params weight()  {return param_;}
  virtual Params bias() { return param_;}
 protected:
  std::vector<Params *> params_; 
 private:
  std::string name_;
  int primitive_;
  Params param_;
  
};

#endif // __NODE_HPP__