#include "node.hpp"
#include "ops.hpp"

Node::Node(std::string name) : name_(name) {
  add_ = NN::Add();
  add_->set_name(name + "/add_");
  ops_.push_back(add_);
}

void Node::RenameOps(std::string name) {
  for (auto itr : ops_) itr->set_name(name + "/" + itr->name());
}

std::vector<EXPR *> Node::construct(const std::vector<EXPR *> &inputs) {
  auto v = new EXPR;
  v->params_ = inputs;
  v->node_ = this;
  return {v};
}

size_t Node::Load(std::string file_name, size_t offset) {
  size_t of = offset;
  std::ifstream s;
  for (auto &itr : params_) {
    of += itr->Load(s, offset);
  }
  return of;
}
