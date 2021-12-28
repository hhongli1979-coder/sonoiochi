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

#include "src/expression/exports/exportConv.h"
#include <memory>
#include "tools/common/node_util.h"
#include "src/expression/ops.h"
#include "nnacl/conv_parameter.h"
namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportConv::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                  std::vector<uint32_t> outputIndex) {
  auto conv_param = reinterpret_cast<const ConvParameter *>(node->OpParam());
  auto convNode = Export::CreateNode(node,inputIndex,outputIndex);
  auto prim = new schema::Conv2DFusionT;
  prim->pad_mode = schema::PadMode_SAME;
  prim->format = schema::Format_NHWC;
  prim->stride = {conv_param->stride_h_, conv_param->stride_w_};
  prim->kernel_size = {conv_param->kernel_h_, conv_param->kernel_w_};
  prim->dilation = {conv_param->dilation_h_, conv_param->dilation_w_};
  prim->out_channel = conv_param->output_channel_;
  prim->in_channel = conv_param->input_channel_;
  prim->group = conv_param->group_;
  convNode->primitive->value.value = prim;
  return convNode;
}

static ExportRegister<ExportConv> reg(schema::PrimitiveType_Conv2DFusion);


}  // namespace lite
}  // namespace mindspore
