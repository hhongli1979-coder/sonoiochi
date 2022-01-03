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
#include "src/expression/net.h"
#include "inner/model_generated.h"
#include "src/tensor.h"
#include "include/errorcode.h"

namespace mindspore {
namespace lite {

class ExportSession {
 public:
  ~ExportSession() { std::cout << "call destructor " << std::endl; }
  ExportSession(std::map<EXPR *, std::list<EXPR *>> &outmap): outmap_(outmap) {}  
  int Init(const std::string model_name, std::string version);
  void UpdateOutput(EXPR *expr, int id) { output_tensors_[expr] = id; }
  int GetOutput(EXPR *expr) { return output_tensors_[expr]; }
  schema::MetaGraphT *&meta_graph() { return meta_graph_; }
  int InOut(const std::vector<EXPR *> &inputs, const std::vector<EXPR *> &outputs);
  bool  IsToDependOnly(EXPR *expr);
 private:
  schema::MetaGraphT *meta_graph_;
  std::unordered_map<EXPR *, int> output_tensors_;  // output tensors per EXPR
  std::map<EXPR *, std::list<EXPR *>> &outmap_;
};

class Export {
 public:
  virtual void MakeEntry(ExportSession *session, Node *node);
  static void ExportReg(schema::PrimitiveType type, Export *exp) { ExportReg_[type] = exp; }
  static Export *Get(schema::PrimitiveType type);

 protected:
  std::vector<uint8_t> ConvertData(std::vector<float> vec) {
    uint8_t *bin_data = reinterpret_cast<uint8_t *>(vec.data());
    size_t size = vec.size() * sizeof(float) / sizeof(uint8_t);
    std::vector<uint8_t> res(bin_data, bin_data + size);
    return res;
  }

  virtual std::unique_ptr<mindspore::schema::CNodeT> CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                std::vector<uint32_t> outputIndex);
  std::unique_ptr<mindspore::schema::TensorT> CreateTensor(std::string name, int type, int data_type,
                                                                 const std::vector<int32_t> dims,int format,
                                                                 const std::vector<uint8_t> &data);
  std::unique_ptr<mindspore::lite::Tensor> ConvertTensor(const schema::TensorT &src_tensor);

 private:
  bool IsToDependOnly(ExportSession *session, EXPR *expr); 
  static std::map<schema::PrimitiveType, Export *> ExportReg_;
};

template <class T>
class ExportRegister {
  public:
  ExportRegister() = delete;
  ExportRegister(schema::PrimitiveType type) {
    auto t = new T;
    Export::ExportReg(type, t);
  }
};

}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_EXPORT_H_