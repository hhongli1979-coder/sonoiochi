#include "node.hpp"
#include "ops.hpp"


Node::Node(std::string name) :name_(name) {
  add_= NN::Add();
  add_->set_name("add_");
  ops_.push_back(add_);
}

void Node::RenameOps(std::string name) {
  for (auto itr: ops_)
    itr->set_name(name + "/" + itr->name());
}



std::vector<VARP *> Node::forward(const std::vector<VARP *> &inputs) {
    auto v = new VARP;
    v->params_ = inputs;
    v->node_ = this;
    return {v};
  }
