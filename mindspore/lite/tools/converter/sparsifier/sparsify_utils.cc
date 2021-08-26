/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "sparsify_utils.h"
#include <cmath>
#include <string>
#include <map>
#include <fstream>
#include <algorithm>
#include <memory>
#include <vector>
#include <set>
#include "tools/common/tensor_util.h"
#include "include/version.h"
#include "ops/concat.h"
#include "ops/crop.h"
#include "ops/eltwise.h"
#include "ops/fusion/activation.h"
#include "ops/fusion/add_fusion.h"
#include "ops/fusion/avg_pool_fusion.h"
#include "ops/fusion/conv2d_fusion.h"
#include "ops/fusion/conv2d_transpose_fusion.h"
#include "ops/fusion/full_connection.h"
#include "ops/fusion/layer_norm_fusion.h"
#include "ops/fusion/max_pool_fusion.h"
#include "ops/fusion/mul_fusion.h"
#include "ops/gather.h"
#include "ops/mat_mul.h"
#include "ops/reshape.h"
#include "ops/split.h"
#include "ops/transpose.h"
#include "tools/converter/ops/ops_def.h"
#include "tools/anf_exporter/anf_exporter.h"
#include "tools/converter/quantizer/bitpacking.h"
#include "src/common/utils.h"
#include "abstract/abstract_value.h"
#include "securec/include/securec.h"

using std::string;
using std::vector;

namespace mindspore::lite::sparsify {
const std::vector<std::string> SparsifyStrategy::conv_types_ = {ops::kNameConv2DFusion, ops::kNameConv2dTransposeFusion};
constexpr int kDim2 = 2;
constexpr int kDim4 = 4;

const int kLstmInputWeightIndex = 1;
const int kLstmStateWeightIndex = 2;
const int kLstmWeightShapeSize = 3;
const int kSingleDirBiasTensorSize = 4;
const int kLstmBiasShapeSize = 2;
const int kLstmBiasIndex = 3;

SparsifyStrategy::SparsifyStrategy(size_t weight_size)
    : m_weight_size_(weight_size) {}

bool SparsifyStrategy::CanConvOpSparsified(const CNodePtr &node) const {
  MS_ASSERT(node != nullptr);
  auto primitive_c = GetValueNode<std::shared_ptr<ops::PrimitiveC>>(node->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  if (!IsContain(conv_types_, primitive_c->name())) {
    return false;
  }
  if (node->size() < 3) {
    return false;
  }
  auto inputNode = node->input(2);
  if (!inputNode->isa<Parameter>()) {
    return false;
  }
  auto paramNode = inputNode->cast<ParameterPtr>();
  auto abstract_base = paramNode->abstract();
  if (abstract_base == nullptr) {
    return false;
  }
  if (!utils::isa<abstract::ShapePtr>(abstract_base->GetShapeTrack())) {
    MS_LOG(INFO) << "Shape of Abstract of parameter should be ShapePtr " << paramNode->name();
    return false;
  }
  auto weight_shape = utils::cast<abstract::ShapePtr>(abstract_base->GetShapeTrack())->shape();
  size_t shapeSize = 1;
  for (auto dim : weight_shape) {
    shapeSize = shapeSize * dim;
  }
  if (shapeSize < m_weight_size_) {
    MS_LOG(INFO) << "shapeSize Invalid!" << shapeSize;
    return false;
  }

  return true;
}

bool SparsifyStrategy::CanOpPostSparsified(const AnfNodePtr &node) {
  MS_ASSERT(node != nullptr);
  if (!node->isa<mindspore::CNode>()) {
    return false;
  }
  const auto cnode = std::dynamic_pointer_cast<mindspore::CNode>(node);

  auto type = NodePrimitiveType(cnode);
  bool contain = false;
  if (type == ops::kNameConv2DFusion) {
    auto vnode = cnode->input(0)->cast<ValueNodePtr>();
    auto src_primitive = GetValueNode<PrimitivePtr>(vnode);
    auto kernelSize = opt::CastToInt(src_primitive->GetAttr(ops::kKernelSize));
    for (auto ks : kernelSize) {
      if (ks != 1) {
        return false;
      }
    }
    contain = true;
  }
  if (!contain) {
    MS_LOG(INFO) << "not sparsify, " << cnode->fullname_with_scope() << " of type: " << type;
  }
  return contain;
}

bool SparsifyStrategy::CanMulOpSparsified(const CNodePtr &node) const {
  MS_ASSERT(node != nullptr);
  auto primitive_c = GetValueNode<std::shared_ptr<ops::PrimitiveC>>(node->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }



  if (node->size() < 3) {
    MS_LOG(INFO) << node->fullname_with_scope() << " input size less!";
    return false;
  }

  auto inputNode1 = node->input(1);
  auto inputNode2 = node->input(2);
  if (inputNode1 == nullptr || inputNode2 == nullptr) {
    MS_LOG(INFO) << node->fullname_with_scope() << " mul input is nullptr!";
    return false;
  }

  ParameterPtr paramNode = nullptr;
  if (inputNode1->isa<Parameter>()) {
    paramNode = inputNode1->cast<ParameterPtr>();
  } else if (inputNode2->isa<Parameter>()) {
    paramNode = inputNode2->cast<ParameterPtr>();
  }

  if (paramNode == nullptr) {
    MS_LOG(INFO) << node->fullname_with_scope() << " invalid paramNode!";
    return false;
  }

  auto abstract_base = paramNode->abstract();
  if (abstract_base == nullptr) {
    MS_LOG(INFO) << "abstract is nullptr";
    return false;
  }

  if (!utils::isa<abstract::ShapePtr>(abstract_base->GetShapeTrack())) {
    MS_LOG(INFO) << "Shape of Abstract of parameter should be ShapePtr " << paramNode->name();
    return false;
  }
  auto weight_shape = utils::cast<abstract::ShapePtr>(abstract_base->GetShapeTrack())->shape();
  size_t shapeSize = 1;
  for (auto dim : weight_shape) {
    shapeSize = shapeSize * dim;
  }
  if (shapeSize < m_weight_size_) {
    MS_LOG(INFO) << "shapeSize Invalid!" << shapeSize;
    return false;
  }

  return true;
}

bool SparsifyStrategy::CanTensorSparsified(const AnfNodePtr &inputNode) const {
  if (inputNode == nullptr) {
    MS_LOG(INFO) << "CanTensorQuantized input is nullptr!";
    return false;
  }
  ParameterPtr paramNode = nullptr;

  if (inputNode->isa<Parameter>()) {
    paramNode = inputNode->cast<ParameterPtr>();
  }

  if (paramNode == nullptr) {
    MS_LOG(INFO) << "CanTensorQuantized invalid paramNode!";
    return false;
  }

  auto abstract_base = paramNode->abstract();
  if (abstract_base == nullptr) {
    MS_LOG(INFO) << "abstract is nullptr";
    return false;
  }

  if (!utils::isa<abstract::ShapePtr>(abstract_base->GetShapeTrack())) {
    MS_LOG(INFO) << "Shape of Abstract of parameter should be ShapePtr " << paramNode->name();
    return false;
  }

  auto weight_shape = utils::cast<abstract::ShapePtr>(abstract_base->GetShapeTrack())->shape();
  if (weight_shape.size() < kDim2) {  // do not quant single dim tensors
    return false;
  }

  size_t shapeSize = 1;
  for (auto dim : weight_shape) {
    shapeSize = shapeSize * dim;
  }
  if (shapeSize < m_weight_size_) {
    MS_LOG(INFO) << "shapeSize Invalid!" << shapeSize;
    return false;
  }

  return true;
}

std::string NodePrimitiveType(const CNodePtr &cnode) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "cnode is null";
    return "";
  }
  auto primitive_c = GetValueNode<std::shared_ptr<ops::PrimitiveC>>(cnode->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is null";
    return "";
  }
  return primitive_c->name();
}

std::vector<int> DataToVector(const string &str) {
  std::vector<int> result;
  auto raw_datas = str;
  auto ind = raw_datas.find(',');
  while (ind != std::string::npos) {
    auto data = raw_datas.substr(0, ind);
    Trim(&data);
    result.push_back(std::stoul(data));
    raw_datas = raw_datas.substr(ind + 1);
    Trim(&raw_datas);
    ind = raw_datas.find(',');
  }
  if (!raw_datas.empty()) {
    result.push_back(std::stoul(raw_datas));
  }
  if (result.empty()) {
    MS_LOG(ERROR) << "result is empty";
  }
  return result;
}

std::vector<std::vector<int>> DataToVectors(const string &str) {
  std::vector<std::vector<int>> result;
  auto raw_datas = str;
  auto ind = raw_datas.find(';');
  while (ind != std::string::npos) {
    auto data = raw_datas.substr(0, ind);
    Trim(&data);
    result.push_back(DataToVector(data));
    raw_datas = raw_datas.substr(ind + 1);
    Trim(&raw_datas);
    ind = raw_datas.find(';');
  }
  if (!raw_datas.empty()) {
    result.push_back(DataToVector(raw_datas));
  }
  if (result.empty()) {
    MS_LOG(ERROR) << "result is empty";
  }
  return result;
}

void ParseInputShape(PostSparsifyConfig *post_sparsify_config, std::string raw_shape) {
  MS_ASSERT(post_sparsify_config != nullptr);
  auto ind = raw_shape.find('/');
  while (ind != std::string::npos) {
    auto shape = raw_shape.substr(0, ind);
    Trim(&shape);
    post_sparsify_config->input_shapes.push_back(DataToVectors(shape));
    raw_shape = raw_shape.substr(ind + 1);
    Trim(&raw_shape);
    ind = raw_shape.find('/');
  }
  if (!raw_shape.empty()) {
    post_sparsify_config->input_shapes.push_back(DataToVectors(raw_shape));
  }
}

void ParseImagePath(PostSparsifyConfig *post_sparsify_config, std::string raw_image_paths) {
  MS_ASSERT(post_sparsify_config != nullptr);
  auto ind = raw_image_paths.find(',');
  while (ind != std::string::npos) {
    auto image_path = raw_image_paths.substr(0, ind);
    Trim(&image_path);
    post_sparsify_config->image_paths.push_back(image_path);
    raw_image_paths = raw_image_paths.substr(ind + 1);
    Trim(&raw_image_paths);
    ind = raw_image_paths.find(',');
  }
  post_sparsify_config->image_paths.push_back(raw_image_paths);
}

void ParseEpochNum(PostSparsifyConfig *post_sparsify_config, const std::string &value) {
  MS_ASSERT(post_sparsify_config != nullptr);
  post_sparsify_config->epoch_num = std::stoul(value);
}

void ParseBatchCount(PostSparsifyConfig *post_sparsify_config, const std::string &value) {
  MS_ASSERT(post_sparsify_config != nullptr);
  post_sparsify_config->batch_count = std::stoul(value);
}

void ParseThreadNum(PostSparsifyConfig *post_sparsify_config, const std::string &value) {
  MS_ASSERT(post_sparsify_config != nullptr);
  post_sparsify_config->thread_num = std::stoul(value);
}

STATUS ParseConfigFile(std::string config_file, PostSparsifyConfig *post_sparsify_config) {
  MS_ASSERT(post_sparsify_config != nullptr);

  if (config_file.empty() || config_file.length() >= PATH_MAX) {
    MS_LOG(ERROR) << "invalid config path!";
    return RET_PARAM_INVALID;
  }
  // check whether config file path is valid
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "New an object failed.";
    return RET_ERROR;
  }
#ifdef _WIN32
    if (_fullpath(resolved_path.get(), config_file.c_str(), kMaxNum1024) != nullptr) {
    config_file = string(resolved_path.get());
  }
#else
    if (realpath(config_file.c_str(), resolved_path.get()) != nullptr) {
      config_file = string(resolved_path.get());
    }
#endif
    std::ifstream fs(config_file.c_str(), std::ifstream::in);
    if (!fs.is_open()) {
      MS_LOG(ERROR) << "config file open failed: " << config_file;
      return RET_PARAM_INVALID;
    }

    std::string INPUT_SHAPES = "input_shapes";
    std::string IMAGE_PATH = "image_path";
    std::string EPOCH_NUM = "epoch_num";
    std::string BATCH_COUNT = "batch_count";
    std::string THREAD_NUM = "thread_num";
    std::string METHOD_X = "method_x";
    std::string MIXED = "mixed";
    std::string MEAN_ERROR_THRESHOLD = "mean_error_threshold";
    std::string BIAS_CORRECTION = "bias_correction";

    std::map<std::string, std::function<void(PostSparsifyConfig *, std::string)>> value_parser;
    value_parser[INPUT_SHAPES] = ParseInputShape;
    value_parser[IMAGE_PATH] = ParseImagePath;
    value_parser[EPOCH_NUM] = ParseEpochNum;
    value_parser[BATCH_COUNT] = ParseBatchCount;
    value_parser[THREAD_NUM] = ParseThreadNum;


    std::string line;
    while (std::getline(fs, line)) {
      Trim(&line);
      if (line.empty()) {
        continue;
      }
      auto index = line.find('=');
      if (index == std::string::npos) {
        MS_LOG(ERROR) << "the config file is invalid, can not find '=', please check";
        return RET_PARAM_INVALID;
      }
      auto key = line.substr(0, index);
      auto value = line.substr(index + 1);
      Trim(&key);
      Trim(&value);
      auto it = value_parser.find(key);
      if (it != value_parser.end()) {
        it->second(post_sparsify_config, value);
      } else {
        MS_LOG(WARNING) << "unsupported parameter: " << key;
      }
    }

    for (const auto &path : post_sparsify_config->image_paths) {
      MS_LOG(DEBUG) << "calibration data_path: " << path;
    }
    MS_LOG(DEBUG) << "batch_count: " << post_sparsify_config->batch_count << "\n"
                  << "thread_num: " << post_sparsify_config->thread_num << "\n";
    fs.close();
    return RET_OK;
}

SessionModel CreateSessionByFuncGraph(const FuncGraphPtr &func_graph, const converter::Flags &flags, int thread_num) {
  SessionModel sm;
  auto meta_graph = Export(func_graph, true, true);
  if (meta_graph == nullptr) {
    MS_LOG(ERROR) << "Export to meta_graph failed";
    return sm;
  }

  // transform
  GraphDefTransform fb_transform;
  fb_transform.SetGraphDef(meta_graph);
  auto status = fb_transform.Transform(flags);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "FBTransform model failed";
    return sm;
  }
  meta_graph->version = Version();

  flatbuffers::FlatBufferBuilder builder(kMaxNum1024);
  auto offset = schema::MetaGraph::Pack(builder, meta_graph);
  builder.Finish(offset);
  schema::FinishMetaGraphBuffer(builder, offset);
  auto size = builder.GetSize();
  auto *content = reinterpret_cast<const char *>(builder.GetBufferPointer());
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer return null";
    return sm;
  }
  auto model = lite::Model::Import(content, size);
  if (model == nullptr) {
    MS_LOG(ERROR) << "Import model failed";
    return sm;
  }

  Context ctx;
  ctx.thread_num_ = thread_num;

  auto session = session::LiteSession::CreateSession(&ctx);
  if (session == nullptr) {
    MS_LOG(ERROR) << "create session failed.";
    model->Free();
    delete meta_graph;
    return sm;
  }

  status = session->CompileGraph(model);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "CompileGraph error";
    model->Free();
    delete meta_graph;
    delete session;
    return sm;
  }
  model->Free();
  delete meta_graph;
  sm.session = session;
  sm.model = model;
  return sm;
}

STATUS CollectCalibInputs(const std::vector<std::string> &input_dirs, size_t count_limited,
                          std::vector<std::vector<std::string>> *inputs) {
  if (inputs == nullptr) {
    MS_LOG(ERROR) << "inputs is null";
    return RET_ERROR;
  }
  auto AddImage = [&inputs](const std::string &file, size_t index) {
    if (index >= inputs->size()) {
      MS_LOG(ERROR) << "images_ size: " << inputs->size() << " but input index: " << index;
      return;
    }
    struct stat buf {};
    if (stat(file.c_str(), &buf) == 0) {
      inputs->at(index).push_back(file);
    } else {
      MS_LOG(WARNING) << "invalid image file path: " << file;
    }
  };

  inputs->resize(input_dirs.size());
  auto input_i = 0;
  bool multi_input = input_dirs.size() > 1;
  for (const auto &image_path : input_dirs) {
    DIR *root = opendir(image_path.c_str());
    if (root == nullptr) {
      MS_LOG(ERROR) << "invalid image path: " << image_path;
      return RET_PARAM_INVALID;
    }
    struct dirent *image_dir = readdir(root);
    size_t count = 0;
    while (image_dir != nullptr) {
      string file_name(image_dir->d_name);
      if (file_name != "." && file_name != "..") {
        const std::string file_path = image_path + "/" + file_name;
        if (multi_input || count == 0 || count < count_limited) {
          AddImage(file_path, input_i);
          count++;
        } else {
          break;
        }
      }
      image_dir = readdir(root);
    }
    std::sort(inputs->at(input_i).begin(), inputs->at(input_i).end());
    if (count_limited != 0 && count_limited < inputs->at(input_i).size()) {
      inputs->at(input_i).resize(count_limited);
    }
    closedir(root);
    input_i++;
  }
  return RET_OK;
}

STATUS CopyInputDataToTensor(size_t input_index, size_t image_index,
                             const std::vector<std::vector<std::string>> &images, mindspore::tensor::MSTensor *tensor) {
  MS_ASSERT(tensor != nullptr);
  if (input_index >= images.size()) {
    MS_LOG(ERROR) << "images_ size: " << images.size() << " but input_index: " << input_index;
    return RET_ERROR;
  }
  if (image_index >= images[input_index].size()) {
    MS_LOG(ERROR) << "images_[input_index] size: " << images[input_index].size() << " but image_index: " << image_index;
    return RET_ERROR;
  }
  string path = images[input_index][image_index];
  MS_LOG(INFO) << "read image: " << path;
  size_t size;
  char *bin_buf = ReadFile(path.c_str(), &size);
  if (bin_buf == nullptr) {
    MS_LOG(ERROR) << "ReadFile return nullptr";
    return RET_NULL_PTR;
  }
  auto data = tensor->MutableData();
  if (data == nullptr) {
    MS_LOG(ERROR) << "Get tensor MutableData return nullptr";
    return RET_NULL_PTR;
  }
  if (size != tensor->Size()) {
    MS_LOG(ERROR) << "the input data is not consistent with model input, file_size: " << size
                  << " input tensor size: " << tensor->Size();
    return RET_ERROR;
  }
  if (memcpy_s(data, tensor->Size(), bin_buf, size) != EOK) {
    MS_LOG(ERROR) << "memcpy data failed.";
    delete[] bin_buf;
    return RET_ERROR;
  }
  delete[] bin_buf;
  return RET_OK;
}

void GetLiteParameter(const AnfNodePtr &node, ParameterPtr *param_node, tensor::TensorPtr *tensor_info) {
  MS_ASSERT(node != nullptr);
  MS_ASSERT(param_node != nullptr);
  MS_ASSERT(tensor_info != nullptr);

  auto op_name = node->fullname_with_scope();

  *param_node = node->cast<ParameterPtr>();
  if (*param_node == nullptr) {
    MS_LOG(INFO) << op_name << " can not cast to ParameterPtr";
    return;
  }
  if (!(*param_node)->has_default()) {
    MS_LOG(INFO) << op_name << " not has_default";
    return;
  }

  *tensor_info = std::static_pointer_cast<tensor::Tensor>((*param_node)->default_param());
  if (*tensor_info == nullptr) {
    MS_LOG(INFO) << "default_param can not cast to tensor::Tensor";
    return;
  }
}


}  // namespace mindspore::lite::sparsify