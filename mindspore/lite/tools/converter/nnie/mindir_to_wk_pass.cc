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

#include "./mindir_to_wk_pass.h"
#include <fcntl.h>
#include <fstream>
#include <unordered_set>

#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/text_format.h"
#include "third_party/libnnie_mapper/include/nnie_mapper_interface.h"
#include "common/utils.h"
#include "common/dynamic_library_loader.h"
#include "deparser/caffe_node_deparser_registry.h"

namespace mindspore {
namespace {
constexpr size_t kMaxLineCount = 9999;
}  // namespace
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

int MindirToWkPass::GraphCNodeConvert(const AnfNodePtr &node, const CNodePtrList &output_cnodes) {
  MS_ASSERT(node != nullptr);
  std::string cnode_name = node->fullname_with_scope();
  auto cnode = utils::cast<CNodePtr>(node);
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "Invalid anf node, which don't have primitive. " << cnode_name;
    return lite::RET_ERROR;
  }

  if (nnie::CheckPrimitiveType(node, prim::kPrimReturn) || nnie::CheckPrimitiveType(node, prim::kPrimMakeTuple) ||
      nnie::CheckPrimitiveType(node, prim::kPrimTupleGetItem)) {
    MS_LOG(DEBUG) << "Return, MakeTuple and TupleGetItem don't need to deparse.";
    return lite::RET_NO_CHANGE;
  }

  std::string op_type_name;
  if (nnie::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed " << cnode->fullname_with_scope();
    return lite::RET_ERROR;
  }

  // process custom op specified by user
  std::unordered_set<std::string> custom_ops = {"Proposal",     "LSTM",     "Normalize",
                                                "PSROIPooling", "Upsample", "PassThrough"};
  if (nnie::CheckPrimitiveType(cnode, prim::kPrimCustom) && custom_ops.find(op_type_name) == custom_ops.end()) {
    op_type_name = "Custom";
  }

  auto caffe_node_deparser = lite::CaffeNodeDeparserRegistry::GetInstance()->GetNodeDeparser(op_type_name);
  if (caffe_node_deparser == nullptr) {
    MS_LOG(ERROR) << "caffe node deparser is unsupported: " << op_type_name;
    return lite::RET_ERROR;
  }

  int status = caffe_node_deparser->deparse(cnode, &caffe_weight_, primitive, output_cnodes);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "caffe node deparser deparse failed: " << op_type_name;
    return status;
  }

  return lite::RET_OK;
}

int MindirToWkPass::AddSegdataFileToWkConfigFile(const std::string &config) {
  std::ofstream fout(config, std::ios::app);
  if (!fout.is_open()) {
    MS_LOG(ERROR) << "Open config file failed.";
    return RET_ERROR;
  }
  std::string wk_directory;
  const size_t last_slash_idx = config.rfind('/');
  if (last_slash_idx != std::string::npos) {
    wk_directory = config.substr(0, last_slash_idx + 1);
  } else {
    wk_directory = "./";
  }
  std::string custom_data_path = wk_directory + "custom_data/";
  CustomNodeInfo *custom_node_info = CustomNodeInfo::GetCustomNodeInfo();
  auto custom_nodes = custom_node_info->GetCustomNodes();
  caffe::NetParameter caffe_model(caffe_weight_);
  for (int i = 0; i < caffe_model.layer_size(); i++) {
    auto layer = caffe_model.layer(i);
    auto layer_name = layer.mutable_name();
    if (layer_name->find("Custom-") == std::string::npos || layer.type() == "Proposal" || layer.type() == "Python") {
      continue;
    }
    auto sub_str = layer_name->substr(layer_name->find("_") + 1);
    auto custom_names = nnie::StringSplit(sub_str, "_");
    for (auto name : custom_names) {
      if (custom_nodes.find(name) == custom_nodes.end() || custom_nodes.at(name).empty()) {
        MS_LOG(ERROR) << "cannot find custom name: " << name;
        return RET_ERROR;
      }
      for (auto idx : custom_nodes.at(name)) {
        std::string file_name = custom_data_path + "seg_data." + name + "." + std::to_string(idx) + ".txt";
        fout << "[image_list] " << file_name << "\n";
        fout << "[mean_file] NULL\n[image_type] 0\n[norm_type] 0\n";
      }
    }
  }
  fout.close();
  return RET_OK;
}

int MindirToWkPass::UpdateWkConfigFile(const string &old_config, const std::string &new_config) {
  std::ifstream fin(old_config, std::ios::in);
  std::ofstream fout(new_config, std::ios::out);
  if (!fin.is_open() || !fout.is_open()) {
    MS_LOG(ERROR) << "Open config file failed.";
    return RET_ERROR;
  }
  char c;
  size_t line_count = 0;
  fin >> std::noskipws;
  while (fin >> c) {
    if (line_count++ > kMaxLineCount) {
      std::cerr << "the line count is exceeds the maximum range 9999.";
      return RET_ERROR;
    }
    if (c == '\n') {
      while (fin >> c) {
        if (c != '\n') {
          fout << "\n" << c;
          break;
        }
      }
    } else {
      fout << c;
    }
  }
  fout << "\n";
  fout.close();
  return AddSegdataFileToWkConfigFile(new_config);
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

  // open nnie_mapper so to get func, avoid cxx11_abi compatibility problem
  std::string nnie_mapper_so;
  auto nnie_mapper_path = std::getenv("NNIE_MAPPER_PATH");
  if (nnie_mapper_path == nullptr) {
    MS_LOG(DEBUG) << "No NNIE_MAPPER_SO, please export NNIE_MAPPER_SO or use the default one.";
    std::string library_path = nnie::GetDynamicLibraryPathProvided();
    if (library_path.empty()) {
      MS_LOG(ERROR) << "Get the default dynamic library path failed.";
      return RET_ERROR;
    }
    nnie_mapper_so = std::string(library_path) + "/libnnie_mapper.so";
  } else {
    nnie_mapper_so = nnie_mapper_path;
  }
  lite::DynamicLibraryLoader dynamic_library_loader{};
  auto status = dynamic_library_loader.Open(nnie_mapper_so.c_str());
  if (status != RET_OK) {
    MS_LOG(ERROR) << "open dynamic library failed. " << nnie_mapper_so;
    return RET_OK;
  }
  bool (*Caffe2Wk)(const char *, const char *, const int32_t, const char *, const int32_t);
  Caffe2Wk = (bool (*)(const char *, const char *, const int32_t, const char *, const int32_t))(
    dynamic_library_loader.GetFunc("GenerateModelBinary"));

  // generate wk file
  bool ret = Caffe2Wk(config_file_.c_str(), model_array, model_array_size, weight_array, weight_array_size);
  dynamic_library_loader.Close();
  delete[] model_array;
  delete[] weight_array;
  if (!ret) {
    MS_LOG(ERROR) << "GenerateModelBinary failed.";
    return lite::RET_ERROR;
  }

  return lite::RET_OK;
}

bool MindirToWkPass::Execute(const api::FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto node_list = api::FuncGraph::TopoSort(graph->get_return());
  int status = lite::RET_OK;

  // mindir to caffeir
  for (auto &node : node_list) {
    if (utils::isa<ParameterPtr>(node)) {
      status = GraphInputConvert(node);
    } else if (utils::isa<CNodePtr>(node)) {
      auto node_map = graph->get_manager()->node_users();
      auto &node_users = node_map[node];
      CNodePtrList output_cnodes;
      for (const auto &node_user : node_users) {
        auto output_cnode = node_user.first->cast<CNodePtr>();
        if (output_cnode != nullptr) {
          output_cnodes.emplace_back(output_cnode);
        }
      }
      status = GraphCNodeConvert(node, output_cnodes);
    }
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "mindir to caffeir failed.";
      return false;
    }
  }

  // update wk config file
  CustomNodeInfo *custom_node_info = CustomNodeInfo::GetCustomNodeInfo();
  auto image_lists = nnie::GetStrFromWkConfigFile(this->config_file_, "image_list");
  size_t image_cnt = image_lists.size() - 1;
  auto custom_nodes = custom_node_info->GetCustomNodes();
  if (!custom_nodes.empty() && custom_nodes.size() != image_cnt) {
    std::string new_wkconfig = this->config_file_ + ".update";
    if (UpdateWkConfigFile(this->config_file_, new_wkconfig) != RET_OK) {
      MS_LOG(ERROR) << "UpdateWkConfigFile failed.";
      return false;
    }
    this->config_file_ = new_wkconfig;
  }

  // caffeir to wk
  status = GenerateWkModel();
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "GenerateWkModel failed.";
    return false;
  }

  return true;
}
}  // namespace opt
}  // namespace mindspore
