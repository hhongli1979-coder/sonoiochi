
#include <vector>
#include <queue>
#include <map>
#include "schema/model_generated.h"

using namespace mindspore::schema;

template <typename T>
bool IsContain(const std::vector<T> &vec, T element) {
  for (auto iter = vec.begin(); iter != vec.end(); iter++) {
    if (*iter == element) {
      return true;
    }
  }
  return false;
}

class TGraph {
  using MapCNode = std::map<int, std::vector<const CNode *>>;
  using MapCNodeIdx = std::map<int, std::vector<int>>;

 public:
  explicit TGraph(const MetaGraph *graph);
  int TopologicalSortNodes(std::vector<CNode *> *nodes);
  void TopologicalSortNodes1(std::vector<const CNode *> *nodes);
  void InitTensorInitRefCount();
  void MemoryTest1(const std::vector<const CNode *> &nodes, std::string file_name = "");

 private:
  MapCNode map_in_;
  MapCNode map_out_;
  MapCNodeIdx map_in_i_;
  MapCNodeIdx map_out_i_;
  std::vector<int> tensor_refcount;
  size_t tensor_size(const Tensor *t);
  void InitRefCount();
  const MetaGraph *graph_;
  std::vector<CNode *> nodes_;
};