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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_MINDIR_TO_WK_PASS_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_MINDIR_TO_WK_PASS_H_

#include <utility>
#include <string>
#include <map>
#include <vector>
#include "proto/nnie_caffe.pb.h"
#include "include/registry/pass_base.h"

namespace mindspore::opt {

class MindirToWkPass : public registry::PassBase {
 public:
  MindirToWkPass() : PassBase("mindir_to_wk_pass") {}
  ~MindirToWkPass() override = default;
  void SetConfigFile(std::string config_file) { config_file_ = std::move(config_file); }
  bool Execute(const api::FuncGraphPtr &graph) override;

 private:
  static bool WriteProtoToTextFile(const std::string &file_path, const caffe::NetParameter &net_parameter);
  static bool WriteProtoToBinaryFile(const std::string &file_path, const caffe::NetParameter &net_parameter);
  int GraphInputConvert(const AnfNodePtr &node);
  int GraphCNodeConvert(const AnfNodePtr &node, const CNodePtrList &output_cnodes);
  int UpdateWkConfigFile(const std::string &old_config, const std::string &new_config);
  int AddSegdataFileToWkConfigFile(const std::string &config);
  int GenerateWkModel();

 protected:
  std::string config_file_;

 private:
  caffe::NetParameter caffe_weight_;
};

class CustomNodeInfo {
 public:
  static CustomNodeInfo *GetCustomNodeInfo() {
    static CustomNodeInfo custom_node_info;
    return &custom_node_info;
  }

  void SetCustomNodes(const std::map<std::string, std::vector<int>> &customs) {
    for (auto pair : customs) {
      std::string name = pair.first;
      replace(name.begin(), name.end(), '_', '-');
      this->custom_names.insert(std::make_pair(name, pair.second));
    }
  }
  std::map<std::string, std::vector<int>> GetCustomNodes() { return this->custom_names; }

 private:
  CustomNodeInfo() = default;
  virtual ~CustomNodeInfo() = default;
  std::map<std::string, std::vector<int>> custom_names;
};
}  // namespace mindspore::opt
#endif  // LITE_MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_MINDIR_TO_WK_PASS_H_
