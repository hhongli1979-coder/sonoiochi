#include <vector>
#include <memory>
#include "expr.hpp"
#include "topological.hpp"
#include "schema/inner/model_generated.h"

using namespace mindspore;

class Export {
 public:
  void MakeMs(EXPR *expr);
  virtual ~Export();
  TGraph *graph_;
  std::unique_ptr<schema::CNodeT> ConvNode(EXPR *expr);

 private:
  int ExportInit(std::string name, std::string version);
  virtual std::unique_ptr<schema::CNodeT> CreateNode(Node *node,std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) = 0;
  
  std::unique_ptr<schema::TensorT> CreateTensor(std::string name, int type,int data_type, const std::vector<int32_t> dims, const std::vector<uint8_t> data);
  std::vector<int> Sort(EXPR *expr);
  std::vector<EXPR *> vertex_;
  schema::MetaGraphT *meta_graph_ = nullptr;
  std::vector<std::vector<int>> input_list_;  // inputs for specific node_id
  
};