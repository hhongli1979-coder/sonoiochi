#include "loop.h"
#include "cfg.h"
#include "graph.h"
#include <fstream>

namespace mindspore {
namespace jit {
namespace graph {

std::string LoopInfo::Dump() const {
  std::stringstream os;
  os << "header: " << header_->id();
  os << " backedge: ";
  for (auto *bb : backedges_) {
    os << bb->id() << " ";
  }
  os << "\n members: ";
  for (auto *bb : loop_members_) {
    os << bb->id() << " ";
  }
  os << "\n exits: ";
  for (auto *bb : exits_) {
    os << bb->id() << " ";
  }
  os << "\n";
  return os.str();
}

LoopFinder::LoopFinder(Graph &graph) : graph_(graph), alloc_(graph.allocator()) {}

void LoopFinder::UpdateLoop2Graph() {
  for (LoopInfo *loop = loops_; loop != nullptr; loop = loop->next()) {
    graph_.AddLoop(loop);
  }
}

void LoopFinder::FormSimpleLoopInfo() {
  const std::unique_ptr<CFG> &cfg = graph_.GetCFG();
  if (cfg == nullptr) {
    return;
  }
  LoopInfo *tail_loop = nullptr;
  for (Block *bb : *cfg) {
    if (!bb->is_loop_head() || bb->GetJumpBB() == nullptr || bb->GetJumpBB()->id() == bb->id()) {
      continue;
    }
    LoopInfo *loop = alloc_.NewLoopInfo<LoopInfo>();
    loop->set_header(bb);
    loop->InsertExit(bb->GetJumpBB());
    for (Block *pred : bb->pred_bbs()) {
      if (pred->instrs().front().bci() > bb->instrs().front().bci()) {
        loop->InsertBackedge(pred);
      }
    }
    if (loops_ == nullptr) {
      loops_ = loop;
      tail_loop = loop;
    } else {
      tail_loop->set_next(loop);
      loop->set_prev(tail_loop);
    }
    for (uint32_t i = bb->id(); i < bb->GetJumpBB()->id(); ++i) {
      loop->InsertLoopMembers(cfg->bb_pool()[i].get());
    }
    tail_loop = loop;
  }
  UpdateLoop2Graph();
}
}  // namespace graph
}  // namespace jit
}  // namespace mindspore