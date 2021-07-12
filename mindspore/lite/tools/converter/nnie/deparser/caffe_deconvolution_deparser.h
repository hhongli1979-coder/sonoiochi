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

#ifndef NNIE_DEPARSER_CAFFE_DECONVOLUTION_DEPARSER_H_
#define NNIE_DEPARSER_CAFFE_DECONVOLUTION_DEPARSER_H_

#include "deparser/caffe_node_deparser.h"
#include "deparser/caffe_node_deparser_registry.h"

namespace mindspore {
namespace lite {
class CaffeDeconvolutionDeparser : public CaffeNodeDeparser {
 public:
  CaffeDeconvolutionDeparser() : CaffeNodeDeparser("Deconvolution") {}
  ~CaffeDeconvolutionDeparser() override = default;
  STATUS deparse(const CNodePtr &node, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                 const CNodePtrList &output_cnodes) override;
};

}  // namespace lite
}  // namespace mindspore

#endif  // NNIE_DEPARSER_CAFFE_DECONVOLUTION_DEPARSER_H_
