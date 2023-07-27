#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_MEMPOOL_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_MEMPOOL_H

#include <vector>
#include <string>

namespace mindspore {
namespace jit {
namespace graph {

template <typename T>
class MemPool {
 public:
  MemPool(const char *file, int line, const char *type_name)
      : decs_(std::string(file) + ":" + std::to_string(line) + " mempool of " + type_name) {}
  ~MemPool() { Clear(__FILE__, __LINE__); }

  template <typename U, typename... Args>
  U *New(Args &&...args) {
    U *r = new U(std::forward<Args>(args)...);
    pool_.emplace_back(r);
    return r;
  }

  void Clear(const char *f, int l) {
    for (auto &i : pool_) {
      delete i;
    }
    pool_.clear();
  }

 private:
  std::vector<T *> pool_;
  std::string decs_;
};

}  // namespace graph
}  // namespace jit
}  // namespace mindspore
#endif
