/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_BACKEND_H_
#define MINDSPORE_CCSRC_BACKEND_BACKEND_H_

#include <map>
#include <memory>
#include <string>
#include "ir/func_graph.h"
#include "base/base_ref.h"
#include "ir/tensor.h"

namespace mindspore {
namespace compile {
class BACKEND_EXPORT Backend {
 public:
  explicit Backend(const std::string &name) : backend_name_(name) {}

  virtual ~Backend() = default;

  virtual string CompileGraph(const FuncGraphPtr &func_graph) { return ""; }

  virtual void RunGraph(const string &graph_info, const VectorRef &args, VectorRef *outputs) { return; }

  virtual FuncGraphPtr BuildGraph(const FuncGraphPtr &graph,
                                  const std::map<std::string, std::shared_ptr<tensor::Tensor>> &init_params) {
    return nullptr;
  }
  virtual string ExportGraph(const std::string &file_name, const FuncGraphPtr &anf_graph, bool is_save_to_file) {
    return "";
  }

  std::string name() { return backend_name_; }

 private:
  std::string backend_name_;
};
}  // namespace compile
}  // namespace mindspore
