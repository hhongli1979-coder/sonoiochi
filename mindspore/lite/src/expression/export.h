#ifndef __EXPORT_HPP__
#define __EXPORT_HPP__

#include <vector>
#include <memory>
#include "expr.hpp"
#include "schema/inner/model_generated.h"
#include "topological.hpp"
#include "src/tensor.h"


using namespace mindspore;

class CommonData {
 public:
  ~CommonData() {
    if (meta_graph_ != nullptr) {
      delete meta_graph_;
      meta_graph_ = nullptr;
    }
  }
  std::vector<EXPR *> vertex_;  // inputs for specific node_id
  mindspore::schema::MetaGraphT *meta_graph_ = nullptr;
  std::vector<std::vector<int>> input_list_;
  std::vector<int> output_tensors_;
};

class Export {
 public:
  Export() {
    common_ = new CommonData;
    common_->input_list_.reserve(EXPR::ItemCount());
    common_->output_tensors_.reserve(EXPR::ItemCount());
  }
  void MakeMs(std::vector<EXPR *> outs);
  CommonData *common() { return common_; }
  virtual ~Export();
  virtual void MakeEntry(EXPR *expr) {}

 protected:
  CommonData *common_ = nullptr;
  std::vector<uint8_t> ConvertData(std::vector<float> vec) {
    uint8_t *bin_data = reinterpret_cast<uint8_t *>(vec.data());
    size_t size = vec.size()*sizeof(float) / sizeof(uint8_t);
    std::vector<uint8_t> res(bin_data,bin_data+size);
    return res;
  }
  
  virtual std::unique_ptr<mindspore::schema::CNodeT> CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                std::vector<uint32_t> outputIndex) {
    return std::unique_ptr<mindspore::schema::CNodeT>();
  }
  std::unique_ptr<mindspore::schema::TensorT> CreateTensor(std::string name, int type, int data_type,
                                                           const std::vector<int32_t> dims, std::vector<uint8_t> data);
  mindspore::lite::Tensor *TensorT2Tensor(mindspore::schema::TensorT *src);
  mindspore::lite::Tensor *ConvertTensor(const schema::TensorT &src_tensor);
 private:
  TGraph *graph_;
  int ExportInit(std::string name, std::string version);
  std::vector<int> Sort(std::vector<EXPR *> vec);
};

#endif  // __EXPORT_HPP__