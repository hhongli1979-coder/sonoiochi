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

#include "tools/converter/nnie/mindir_to_wk_pass.h"
#include <fcntl.h>
#include <fstream>

#ifdef CONVERT_NNIE
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/text_format.h"
#include "third_party/libnnie_mapper/include/nnie_mapper_interface.h"
#endif

#include "tools/converter/converter_context.h"

#include "tools/converter/nnie/utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/nnie/deparser/caffe_node_deparser_registry.h"

namespace mindspore {
namespace opt {
bool MindirToWkPass::WriteProtoToTextFile(const std::string &file_path, const caffe::NetParameter &net_parameter) {
  int fd = open(file_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  auto output = new google::protobuf::io::FileOutputStream(fd);
  bool ret = google::protobuf::TextFormat::Print(net_parameter, output);
  if (!ret) {
    MS_LOG(ERROR) << "Write proto to text file failed.";
  }
  delete output;
  close(fd);
  return ret;
}

bool MindirToWkPass::WriteProtoToBinaryFile(const std::string &file_path, const caffe::NetParameter &net_parameter) {
  std::ofstream ofs(file_path, std::ios::out | std::ios::trunc | std::ios::binary);
  bool ret = net_parameter.SerializeToOstream(&ofs);
  if (!ret) {
    MS_LOG(ERROR) << "Write proto to binary file failed.";
  }
  ofs.close();
  return ret;
}

int MindirToWkPass::GraphInputConvert(const AnfNodePtr &node) {
  MS_ASSERT(node != nullptr);
  auto param_node = node->cast<ParameterPtr>();
  if (param_node->has_default()) {
    MS_LOG(INFO) << "This isn't graph input, don't need to convert.";
    return lite::RET_NO_CHANGE;
  }
  // convert anf input to caffe input
  auto abstract_base = param_node->abstract();
  if (abstract_base == nullptr) {
    MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << param_node->name();
    return lite::RET_PARAM_INVALID;
  }
  if (!utils::isa<abstract::AbstractTensorPtr>(abstract_base)) {
    MS_LOG(ERROR) << "Abstract of parameter should be abstract tensor, " << param_node->name();
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  auto abstract_tensor = utils::cast<abstract::AbstractTensorPtr>(abstract_base);
  auto type_ptr = abstract_tensor->element()->GetTypeTrack();
  MS_ASSERT(type_ptr != nullptr);
  if (!utils::isa<abstract::ShapePtr>(abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << param_node->name();
    return lite::RET_PARAM_INVALID;
  }
  auto shape_vector = utils::cast<abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
  auto layer_param = caffe_weight_.add_layer();
  layer_param->set_name(param_node->name());
  layer_param->set_type("Input");
  layer_param->add_top(param_node->name());
  auto input_param = layer_param->mutable_input_param();
  auto input_shape = input_param->add_shape();
  for (auto &v : shape_vector) {
    input_shape->add_dim(v);
  }
  return lite::RET_OK;
}

int MindirToWkPass::GraphCNodeConvert(const AnfNodePtr &node) {
  MS_ASSERT(node != nullptr);
  std::string cnode_name = node->fullname_with_scope();
  auto cnode = utils::cast<CNodePtr>(node);
  auto primtive = GetValueNode<PrimitivePtr>(cnode->input(0));
  if (primtive == nullptr) {
    MS_LOG(ERROR) << "Invalid anf node, which don't have primitive. " << cnode_name;
    return lite::RET_ERROR;
  }

  if (opt::CheckPrimitiveType(node, prim::kPrimReturn)) {
    MS_LOG(INFO) << "Return CNode don't need to deparse.";
    return lite::RET_NO_CHANGE;
  }

  std::string op_type_name;
  if (lite::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed " << cnode->fullname_with_scope();
    return lite::RET_ERROR;
  }

  auto caffe_node_deparser = lite::CaffeNodeDeparserRegistry::GetInstance()->GetNodeDeparser(op_type_name);
  if (caffe_node_deparser == nullptr) {
    MS_LOG(ERROR) << "caffe node deparser is unsupported: " << op_type_name;
    return lite::RET_ERROR;
  }

  int status = caffe_node_deparser->deparse(cnode, &caffe_weight_, primtive);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "caffe node deparser deparse failed: " << op_type_name;
    return status;
  }

  return lite::RET_OK;
}

int MindirToWkPass::GenerateWkModel() {
  // get caffe_model from caffe_weight_
  caffe::NetParameter caffe_model(caffe_weight_);
  for (int i = 0; i < caffe_model.layer_size(); i++) {
    caffe_model.mutable_layer(i)->clear_blobs();
  }

  auto model_array_size = caffe_model.ByteSizeLong();
  if (model_array_size == 0) {
    MS_LOG(ERROR) << "Caffe model array size must be greater than 0.";
    return lite::RET_ERROR;
  }
  auto model_array = new (std::nothrow) char[model_array_size];
  if (model_array == nullptr) {
    MS_LOG(ERROR) << "New caffe model array failed.";
    return lite::RET_ERROR;
  }
  if (!caffe_model.SerializeToArray(model_array, static_cast<int32_t>(model_array_size))) {
    MS_LOG(ERROR) << "Caffe model serialize to array failed.";
    delete[] model_array;
    return lite::RET_ERROR;
  }

  auto weight_array_size = caffe_weight_.ByteSizeLong();
  if (weight_array_size == 0) {
    MS_LOG(ERROR) << "Caffe weight array size must be greater than 0.";
    return lite::RET_ERROR;
  }
  auto weight_array = new (std::nothrow) char[weight_array_size];
  if (weight_array == nullptr) {
    MS_LOG(ERROR) << "New caffe weight array failed.";
    return lite::RET_ERROR;
  }
  if (!caffe_weight_.SerializeToArray(weight_array, static_cast<int32_t>(weight_array_size))) {
    MS_LOG(ERROR) << "Write caffe weight proto to array failed.";
    delete[] model_array;
    delete[] weight_array;
    return lite::RET_ERROR;
  }

  // generate wk file
  bool ret = GenerateModelBinary(config_file_.c_str(), model_array, model_array_size, weight_array, weight_array_size);
  delete[] model_array;
  delete[] weight_array;
  if (!ret) {
    MS_LOG(ERROR) << "GenerateModelBinary failed.";
    return lite::RET_ERROR;
  }

  return lite::RET_OK;
}

bool MindirToWkPass::Run(const FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto node_list = TopoSort(graph->get_return());
  int status = lite::RET_OK;

  // mindir to caffeir
  for (auto &node : node_list) {
    if (utils::isa<ParameterPtr>(node)) {
      status = GraphInputConvert(node);
    } else if (utils::isa<CNodePtr>(node)) {
      status = GraphCNodeConvert(node);
    }
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
      MS_LOG(ERROR) << "mindir to caffeir failed.";
      return false;
    }
  }

  // caffeir to wk
  status = GenerateWkModel();
  if (status != RET_OK) {
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "GenerateWkModel failed.";
    return false;
  }

  return true;
}
}  // namespace opt
}  // namespace mindspore
