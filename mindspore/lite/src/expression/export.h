/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#ifndef MINDSPORE_LITE_SRC_EXPRESSION_EXPORT_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_EXPORT_H_

#include <vector>
#include <memory>
#include "src/expression/expr.h"
#include "inner/model_generated.h"
#include "src/expression/topological.h"
#include "src/tensor.h"
#include "include/errorcode.h"



namespace mindspore {
 namespace lite { 

class CommonData {
 public:
  explicit CommonData(int n) {
    input_list_.resize(n);
    output_tensors_.resize(n,0);
    vertex_.resize(n,nullptr);
  }
  ~CommonData() {
    if (meta_graph_ != nullptr) {
      delete meta_graph_;
      meta_graph_ = nullptr;
    }
  }
  int GetInput(int id, int num) {
    return input_list_.at(id).at(num);
  }  
  void UpdateInput(int id, int num) {
    input_list_[id].push_back(num);
  }
  void UpdateOutput(int id) {
     output_tensors_[id] = meta_graph_->allTensors.size();
  }
  int GetOutput(int id) { return output_tensors_[id];} 
  std::vector<EXPR *> vertex_;  // inputs for specific node_id
  mindspore::schema::MetaGraphT *meta_graph_ = nullptr;
  private:
  std::vector<int> output_tensors_;
  std::vector<std::vector<int>> input_list_;  // input per node (expr)
};

class Export {
 public:
  Export() {
    common_ = new CommonData(EXPR::ItemCount());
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
                                                           const std::vector<int32_t> dims, std::vector<uint8_t> &&data={});
  mindspore::lite::Tensor *ConvertTensor(const schema::TensorT &src_tensor);
 private:
  TGraph *graph_;
  int ExportInit(std::string name, std::string version);
  std::vector<int> Sort(std::vector<EXPR *> vec);
};

}
}  // namespace

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_EXPORT_H_