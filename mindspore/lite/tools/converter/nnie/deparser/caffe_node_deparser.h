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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PARSER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PARSER_H_

#include <vector>
#include <string>
#include <utility>
#include "base/base.h"
#include "ir/anf.h"
#include "proto/nnie_caffe.pb.h"
#include "tools/converter/nnie/utils.h"
#include "tools/converter/converter_context.h"

namespace mindspore {
namespace lite {
constexpr auto kTopName = "top_name";

class CaffeNodeDeparser {
 public:
  explicit CaffeNodeDeparser(std::string node_name) : name(std::move(node_name)) {}
  virtual ~CaffeNodeDeparser() = default;
  virtual STATUS deparse(const CNodePtr &node, caffe::NetParameter *net_param, const PrimitivePtr &prim) = 0;

 protected:
  static STATUS SetBottomTopLayer(const CNodePtr &cnode, caffe::LayerParameter *layer_param);

 private:
  const std::string name;
};

}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PARSER_H_
