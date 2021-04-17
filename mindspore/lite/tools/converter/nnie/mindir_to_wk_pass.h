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
#ifdef CONVERT_NNIE
#include "proto/nnie_caffe.pb.h"
#else
#include "proto/caffe.pb.h"
#endif
#include "tools/converter/converter_flags.h"
#include "backend/optimizer/common/pass.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore::opt {

class MindirToWkPass : public Pass {
 public:
  MindirToWkPass() : Pass("mindir_to_wk_pass") {}
  ~MindirToWkPass() override = default;
  void SetConfigFile(std::string config_file) { config_file_ = std::move(config_file); }
  bool Run(const FuncGraphPtr &graph) override;

 private:
  static bool WriteProtoToTextFile(const std::string &file_path, const caffe::NetParameter &net_parameter);
  static bool WriteProtoToBinaryFile(const std::string &file_path, const caffe::NetParameter &net_parameter);
  int GraphInputConvert(const AnfNodePtr &node);
  int GraphCNodeConvert(const AnfNodePtr &node);
  int GenerateWkModel();

 protected:
  std::string config_file_;

 private:
  caffe::NetParameter caffe_weight_;
};
}  // namespace mindspore::opt
#endif  // LITE_MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_MINDIR_TO_WK_PASS_H_
