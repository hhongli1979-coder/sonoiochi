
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

class Graph {
  using MapCNode = std::map<int, std::vector<const CNode *>>;

 public:
  explicit Graph(const MetaGraph *graph);
  int TopologicalSortNodes(std::vector<CNode *> *nodes);
  void InitTensorInitRefCount();

 private:
  MapCNode map_in_;
  MapCNode map_out_;
  std::vector<int> tensor_refcount;
  const MetaGraph *graph_;
};