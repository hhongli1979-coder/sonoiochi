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

#ifndef NNIE_NNIE_PARSER_H_
#define NNIE_NNIE_PARSER_H_

#include <vector>
#include <string>
#include <utility>
#include "base/base.h"
#include "ir/anf.h"
#include "proto/nnie_caffe.pb.h"
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::STATUS;

namespace mindspore {
namespace lite {
constexpr auto kTopName = "top_name";
class CaffeNodeDeparser {
 public:
  explicit CaffeNodeDeparser(std::string node_name) : name(std::move(node_name)) {}
  virtual ~CaffeNodeDeparser() = default;
  virtual STATUS deparse(const CNodePtr &node, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                         const CNodePtrList &output_cnodes) = 0;

 protected:
  static STATUS SetBottomTopLayer(const CNodePtr &cnode, caffe::LayerParameter *layer_param,
                                  const CNodePtrList &output_cnodes);

 private:
  const std::string name;
};

STATUS AddBlob(const CNodePtr &cnode, caffe::LayerParameter *layer_param);
STATUS SubDeparserAddBlob(const CNodePtr &cnode, caffe::LayerParameter *layer_param);
STATUS DivDeparserAddBlob(const CNodePtr &cnode, caffe::LayerParameter *layer_param);

}  // namespace lite
}  // namespace mindspore

#endif  // NNIE_NNIE_PARSER_H_
