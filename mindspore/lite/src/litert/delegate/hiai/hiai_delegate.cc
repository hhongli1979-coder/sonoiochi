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

#include <unordered_set>
#include <numeric>
#include <filesystem>
#include <iostream>
#include "include/model.h"
#include "hiai_delegate.h"
#include "src/common/log_adapter.h"
#include "src/common/file_utils.h"
#include "hiai_model_kernel.h"
#include "schema/model_generated.h"
#include "schema/ops_generated.h"
#include "flatbuffers/flatbuffers.h"
#include "litert/tensor_category.h"

namespace {
constexpr int32_t kNum2 = 2;
static constexpr int kBitNum1 = 1;
static constexpr int kBitNum8 = 8;
static constexpr int kBitNum16 = 16;
}  // namespace

namespace mindspore {
namespace lite {
Status HIAIDelegate::Init() {
  is_support_npu_ = IsSupportNPU();
  if (is_support_npu_) {
    MS_LOG(WARNING)
      << "Current platform support NPU, set frequency to 3, device type to NPU. Original frequency value is "
      << frequency_type_ << " device type is CPU by default.";
    device_type_ = 0;
    frequency_type_ = 3;
  }
  return kSuccess;
}

bool HIAIDelegate::NeedBitUpackCheck(const schema::Tensor &src_tensor) {
  if (src_tensor.enableHuffmanCode()) {
    return true;
  }
  bool need_bit_unpack = src_tensor.quantParams() != nullptr && src_tensor.quantParams()->size() > 0 &&
                         src_tensor.quantParams()->Get(0) != nullptr;
  if (need_bit_unpack) {
    auto num_bits = src_tensor.quantParams()->Get(0)->numBits();
    need_bit_unpack = ((num_bits >= kBitNum1 && num_bits < kBitNum8) || (num_bits > kBitNum8 && num_bits < kBitNum16));
  }

  return need_bit_unpack;
}

int HIAIDelegate::DecompressTensor(const schema::Tensor &src_tensor) {
  if (src_tensor.weightQuantCompressType() == schema::WeightQuantCompressType_FSE ||
      src_tensor.weightQuantCompressType() == schema::WeightQuantCompressType_INDEXING ||
      src_tensor.weightQuantCompressType() == schema::WeightQuantCompressType_SPARSE) {
    return RET_NOT_SUPPORT;
  }
  if (!NeedBitUpackCheck(src_tensor)) {
    return RET_NO_CHANGE;
  }
  MS_LOG(ERROR) << "DecompressTensor Error.";
  return RET_ERROR;
}

Status HIAIDelegate::CheckTensorSupported(const schema::Tensor *primitive) {
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is nullptr, which type is Tensor.";
    return mindspore::kLiteSuccessExit;
  }

  int32_t data_type = primitive->dataType();
  if (data_type <= kTypeUnknown || data_type >= kMonadTypeEnd) {
    MS_LOG(ERROR) << "invalid data type. " << data_type;
    return mindspore::kLiteSuccessExit;
  }

  if (primitive->dims() == nullptr) {
    MS_LOG(DEBUG) << "Dims of tensor is nullptr";
    return mindspore::kLiteSuccessExit;
  }

  if (data_type == kObjectTypeTensorType) {
    MS_LOG(ERROR) << "Not support TensorList.";
    return mindspore::kLiteNotSupport;
  }

  if (primitive->data() == nullptr || primitive->data()->size() <= 0) {
    MS_LOG(DEBUG) << "No valid data converted.";
    return mindspore::kSuccess;
  } else {
    auto ret = DecompressTensor(*primitive);
    if (ret == RET_NO_CHANGE) {
    } else {
      MS_LOG(ERROR) << "Not support Decompress Tensor.";
      return mindspore::kLiteNotSupport;
    }
  }
  return mindspore::kSuccess;
}

int HIAIDelegate::CompareVersion(const std::string &version1, const std::string &version2) {
  std::istringstream iss1(version1);
  std::istringstream iss2(version2);
  std::string string1;
  std::string string2;
  while (!iss1.eof() || !iss2.eof()) {
    getline(iss1, string1, '.');
    getline(iss2, string2, '.');
    if (stoi(string1) > stoi(string2)) return 1;
    if (stoi(string1) < stoi(string2)) return -1;
    string1 = string2 = "0";
  }
  return lite::RET_OK;
}

bool HIAIDelegate::CheckDDKVerGreatEqual(const std::string &spec_version) {
  auto client = std::make_shared<hiai::AiModelMngerClient>();
  if (client->GetVersion() != nullptr) {
    std::string version = client->GetVersion();
    int ret = CompareVersion(version, spec_version);
    if (ret < lite::RET_OK) {
      MS_LOG(WARNING) << "DDK Version " << version << " less than " << spec_version;
      return false;
    }
  } else {
    MS_LOG(WARNING) << "Get DDK Version failed!";
    return false;
  }
  return true;
}

bool HIAIDelegate::IsSupportNPU() {
  // Avoid multiple checks
  if (CheckDDKVerGreatEqual("100.320.011.019")) {
    is_support_npu_ = true;
    MS_LOG(INFO) << "Current device supports NPU.";
  } else {
    is_support_npu_ = false;
    MS_LOG(WARNING) << "Current device does not support NPU.";
  }
  return is_support_npu_;
}

void HIAIDelegate::ShallowCopyLiteGraph(const lite::LiteGraph &lite_graph) {
  std::vector<LiteGraph::Node *> node_list;
  node_list.reserve(lite_graph.all_nodes_.size());
  MS_LOG(INFO) << "HIAIDelegate ShallowCopyLiteGraph start.";
  // copy node
  for (auto node : lite_graph.all_nodes_) {
    auto new_node = new (std::nothrow) LiteGraph::Node(*node);
    if (new_node == nullptr) {
      MS_LOG(ERROR) << "New LiteGraph node failed. Origin node:" << node->name_;
      for (auto cur_node : node_list) {
        delete cur_node;
      }
      return;
    }
    node_list.emplace_back(new_node);
  }
  // copy subgraph
  std::vector<LiteGraph::SubGraph *> subgraph_list;
  for (auto subgraph : lite_graph.sub_graphs_) {
    auto new_subgraph = new (std::nothrow) LiteGraph::SubGraph(*subgraph);
    if (new_subgraph == nullptr) {
      MS_LOG(ERROR) << "New LiteGraph::Subgraph failed. Origin graph:" << subgraph->name_;
      for (auto cur_subgraph : subgraph_list) {
        delete cur_subgraph;
      }
      return;
    }
    subgraph_list.emplace_back(new_subgraph);
  }
  for (auto tensor : lite_graph.all_tensors_) {
    Status ret = CheckTensorSupported(static_cast<const schema::Tensor *>(tensor));
    if (ret == kLiteError) {
      MS_LOG(ERROR) << "Tensor supported check failed.";
      return;
    }
  }

  lite_graph_ = new (std::nothrow) lite::LiteGraph();
  if (lite_graph_ == nullptr) {
    MS_LOG(ERROR) << "New LiteGraph failed.";
    delete lite_graph_;
    return;
  }

  lite_graph_->name_ = lite_graph.name_;
  lite_graph_->version_ = lite_graph.version_;
  lite_graph_->input_indices_ = lite_graph.input_indices_;
  lite_graph_->output_indices_ = lite_graph.output_indices_;
  lite_graph_->all_tensors_ = lite_graph.all_tensors_;
  lite_graph_->all_nodes_ = node_list;
  lite_graph_->sub_graphs_ = subgraph_list;
  MS_LOG(INFO) << "HIAIDelegate ShallowCopyLiteGraph success. all_tensors_ size "
               << lite_graph_->all_tensors_.size() << " all_nodes_ size " << lite_graph_->all_nodes_.size()
               << " sub_graphs_ size " << lite_graph_->sub_graphs_.size() << " sub_graphs_[0] input_indices_ size "
               << lite_graph_->sub_graphs_[0]->input_indices_.size() << " sub_graphs_[0] output_indices_ size "
               << lite_graph_->sub_graphs_[0]->output_indices_.size();
}

bool HIAIDelegate::IsCustomModel() const {
  // check if there is only one Cutsom kernel in LiteModel.
  if (lite_graph_ == nullptr) {
    MS_LOG(ERROR) << "Current lite graph is null.";
    return false;
  }
  if (lite_graph_->all_nodes_.size() != 1) {
    MS_LOG(ERROR) << "Current node num in lite graph is:" << lite_graph_->all_nodes_.size() << ".";
    return false;
  }
  auto node = lite_graph_->all_nodes_[0];
  if (node == nullptr) {
    MS_LOG(ERROR) << "Current node is null in lite graph.";
    return false;
  }
  if (node->node_type_ != mindspore::schema::PrimitiveType_Custom) {
    MS_LOG(ERROR) << "Current node type is:" << node->node_type_ << ", expected type is PrimitiveType_Custom.";
    return false;
  }
  return true;
}

Status HIAIDelegate::Build(DelegateModel<schema::Primitive> *model) {
  MS_LOG(INFO) << "Choose to build offline inference model";
  if (!IsCustomModel()) {
    MS_LOG(ERROR) << "not third party model";
    return kLiteError;
  }
  // Get Node Tensor
  auto node = lite_graph_->all_nodes_[0];
  MS_CHECK_TRUE_RET(node != nullptr, kLiteError);
  auto input_num = node->input_indices_.size();  // node 的输入
  // at least one input and one OM model buffer(as the last constant input)
  MS_CHECK_TRUE_RET(input_num >= kNum2, kLiteError);
  MS_CHECK_TRUE_RET(lite_graph_->all_tensors_.size() >= kNum2, kLiteError);
  auto input_tensor = lite_graph_->all_tensors_[node->input_indices_[0]];
  MS_CHECK_TRUE_RET(input_tensor != nullptr, kLiteError);
  auto model_tensor = lite_graph_->all_tensors_[node->input_indices_[input_num - 1]];
  MS_CHECK_TRUE_RET(model_tensor != nullptr, kLiteError);
  MS_CHECK_TRUE_RET(model_tensor->data() != nullptr, kLiteError);
  model_buffer_ = const_cast<uint8_t *>(model_tensor->data()->data());
  model_size_ = model_tensor->data()->size();
  MS_LOG(DEBUG) << "Model input size:" << model->inputs().size() << ", output size:" << model->outputs().size() << ".";
  auto hiai_model_kernel = new (std::nothrow)
    HIAIModelKernel(model->inputs(), model->outputs(), model_buffer_, model_size_, frequency_type_, device_type_);
  if (hiai_model_kernel == nullptr) {
    MS_LOG(ERROR) << "new HIAIModelKernel failed";
    return kLiteError;
  }
  (void)model->Replace(model->BeginKernelIterator(), model->EndKernelIterator(), hiai_model_kernel);
  MS_LOG(INFO) << "Replace kernel in HIAIDelegate success.";
  return kSuccess;
}

void HIAIDelegate::FreeLiteGraph(lite::LiteGraph **liteGraph) {
  if (liteGraph != nullptr && *liteGraph != nullptr) {
    MS_LOG(INFO) << "start to free LiteGraph.";
    auto graph = *liteGraph;
    graph->name_.clear();
    graph->input_indices_.clear();
    graph->output_indices_.clear();
    MS_LOG(INFO) << "Destroying  nodes.";

    for (size_t idx = 0; idx < graph->all_nodes_.size(); idx++) {
      if (graph->all_nodes_[idx] != nullptr) {
        delete graph->all_nodes_[idx];
        graph->all_nodes_[idx] = nullptr;
      }
    }
    MS_LOG(INFO) << "Destroying  subgraphs.";

    for (size_t idx = 0; idx < graph->sub_graphs_.size(); idx++) {
      if (graph->sub_graphs_[idx] != nullptr) {
        delete graph->sub_graphs_[idx];
        graph->sub_graphs_[idx] = nullptr;
      }
    }
    delete graph;
    *liteGraph = nullptr;
  } else {
    MS_LOG(WARNING) << "nnrt_lite_graph is nullptr, no need to free.";
  }
}

HIAIDelegate::~HIAIDelegate() {
  delete lite_graph_;
  lite_graph_ = nullptr;
  if (lite_graph_ != nullptr) {
    MS_LOG(ERROR) << "Delete HIAIDelegate.";
  }
}
}  // namespace lite
}  // namespace mindspore