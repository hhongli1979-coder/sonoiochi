#include "pipeline/jit/pi/graph_capture/local_liveness.h"
#include "pipeline/jit/pi/graph_capture/cfg.h"
#include "pipeline/jit/pi/common.h"

namespace mindspore {
namespace jit {
namespace graph {

BitMap Liveness::CollectAlive(int start_bci) const {
  PyCodeObject *co = cfg_->GetCodeObject();
  Block *cur = nullptr;
  for (const auto &i : cfg_->bb_pool()) {
    if (start_bci >= i->begin_ci() && start_bci < i->end_ci()) {
      cur = i.get();
      break;
    }
  }
  MS_EXCEPTION_IF_NULL(cur);
  if (start_bci == cur->begin_ci()) {
    return alive_[cur->id()];
  }
  BitMap read(co->co_nlocals);
  BitMap write(co->co_nlocals);
  for (int bci = start_bci; bci < cur->end_ci(); ++bci) {
    Liveness::BuildRW(*cfg_->instr_pool()[bci], &read, &write);
  }
  for (const auto &i : cur->succ_bbs()) {
    read.Or(alive_[i->id()]);
  }
  return read;
}

void Liveness::BuildRW(const Instr &instr, BitMap *read, BitMap *write) {
  if (instr.op() == STORE_FAST || instr.op() == DELETE_FAST) {
    if (!read->Get(instr.arg())) {
      write->Set(instr.arg());
    }
    return;
  }
  if (instr.op() == LOAD_FAST) {
    if (!write->Get(instr.arg())) {
      read->Set(instr.arg());
    }
    return;
  }
}

void Liveness::Init() {
  PyCodeObject *co = cfg_->GetCodeObject();
  const auto &bb = cfg_->bb_pool();
  int block_count = bb.size();
  read_.resize(block_count, BitMap(co->co_nlocals));
  write_.resize(block_count, BitMap(co->co_nlocals));
  alive_.resize(block_count, BitMap(co->co_nlocals));
  alive_effect_.resize(block_count, BitMap(co->co_nlocals));

  for (const auto &block : cfg_->bb_pool()) {
   int id = block->id();
   for (int bci = block->begin_ci(); bci != block->end_ci(); ++bci) {
     Liveness::BuildRW(*cfg_->instr_pool()[bci], &read_[id], &write_[id]);
   }
  }
  
  std::vector<Block *> list;
  auto out = std::back_inserter(list);
  std::transform(bb.begin(), bb.end(), out, [](const std::unique_ptr<Block> &i) { return i.get(); });
  while (!list.empty()) {
    Block *cur = list.back();
    list.pop_back();
    Propagate(cur, &list);
  }
}

void Liveness::Propagate(Block *cur, std::vector<Block *> *list) {
  int index = cur->id();
  alive_[index].Or(alive_effect_[index]);
  alive_[index].Diff(write_[index]);
  alive_[index].Or(read_[index]);

  for (auto i : cur->pred_bbs()) {
    int next = i->id();
    if (alive_effect_[next].OrWithChange(alive_[index])) {
      list->push_back(i);
    }
  }
}

} // namespace graph
} // namespace jit
} // namespace mindspore