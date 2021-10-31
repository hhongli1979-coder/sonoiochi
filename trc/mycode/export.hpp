#ifndef __EXPORT_HPP__
#define __EXPORT_HPP__

#include <vector>
#include <memory>
#include "expr.hpp"
#include "topological.hpp"
#include "nnacl/tensor_c.h"
#include "schema/inner/model_generated.h"

using namespace mindspore;

class Export {
 public:
  void MakeMs(std::vector<EXPR *> outs);
  explicit Export(int num) {input_list_.reserve(num);}
  virtual ~Export();
  TGraph *graph_;
 private:
  int ExportInit(std::string name, std::string version);
  virtual std::unique_ptr<schema::CNodeT> CreateNode(Node *node,std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
    return std::unique_ptr<schema::CNodeT>();
  }

  std::unique_ptr<schema::TensorT> CreateTensor(std::string name, int type,int data_type, const std::vector<int32_t> dims, std::vector<uint8_t> &data);
  int TensorT2TensorC(schema::TensorT *src, TensorC *dst );
  std::vector<int> Sort(std::vector<EXPR *> vec);
  std::vector<EXPR *> vertex_;
  schema::MetaGraphT *meta_graph_ = nullptr;
  std::vector<std::vector<int>> input_list_;  // inputs for specific node_id
  
};

#endif // __EXPORT_HPP__