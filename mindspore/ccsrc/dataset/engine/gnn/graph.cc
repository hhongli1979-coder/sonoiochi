/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "dataset/engine/gnn/graph.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <utility>

#include "dataset/core/tensor_shape.h"

namespace mindspore {
namespace dataset {
namespace gnn {

Graph::Graph(std::string dataset_file, int32_t num_workers)
    : dataset_file_(dataset_file), num_workers_(num_workers), random_walk_(*this) {
  MS_LOG(INFO) << "num_workers:" << num_workers;
}

Status Graph::GetNodes(NodeType node_type, NodeIdType node_num, std::shared_ptr<Tensor> *out) {
  auto itr = node_type_map_.find(node_type);
  if (itr == node_type_map_.end()) {
    std::string err_msg = "Invalid node type:" + std::to_string(node_type);
    RETURN_STATUS_UNEXPECTED(err_msg);
  } else {
    if (node_num == -1) {
      RETURN_IF_NOT_OK(CreateTensorByVector<NodeIdType>({itr->second}, DataType(DataType::DE_INT32), out));
    } else {
    }
  }
  return Status::OK();
}

Status Graph::GetNodeById(const NodeIdType &node_num, std::shared_ptr<Node> *node) {
  if (node_id_map_.count(node_num)) {
    *node = node_id_map_[node_num];
  } else {
    node = nullptr;
    RETURN_STATUS_UNEXPECTED("Failed find node");
  }
  return Status::OK();
}

template <typename T>
Status Graph::CreateTensorByVector(const std::vector<std::vector<T>> &data, DataType type,
                                   std::shared_ptr<Tensor> *out) {
  if (!type.IsCompatible<T>()) {
    RETURN_STATUS_UNEXPECTED("Data type not compatible");
  }
  if (data.empty()) {
    RETURN_STATUS_UNEXPECTED("Input data is empty");
  }
  std::shared_ptr<Tensor> tensor;
  size_t m = data.size();
  size_t n = data[0].size();
  RETURN_IF_NOT_OK(Tensor::CreateTensor(
    &tensor, TensorImpl::kFlexible, TensorShape({static_cast<dsize_t>(m), static_cast<dsize_t>(n)}), type, nullptr));
  T *ptr = reinterpret_cast<T *>(tensor->GetMutableBuffer());
  for (auto id_m : data) {
    CHECK_FAIL_RETURN_UNEXPECTED(id_m.size() == n, "Each member of the vector has a different size");
    for (auto id_n : id_m) {
      *ptr = id_n;
      ptr++;
    }
  }
  tensor->Squeeze();
  *out = std::move(tensor);
  return Status::OK();
}

template <typename T>
Status Graph::ComplementVector(std::vector<std::vector<T>> *data, size_t max_size, T default_value) {
  if (!data || data->empty()) {
    RETURN_STATUS_UNEXPECTED("Input data is empty");
  }
  for (std::vector<T> &vec : *data) {
    size_t size = vec.size();
    if (size > max_size) {
      RETURN_STATUS_UNEXPECTED("The max_size parameter is abnormal");
    } else {
      for (size_t i = 0; i < (max_size - size); ++i) {
        vec.push_back(default_value);
      }
    }
  }
  return Status::OK();
}

Status Graph::GetEdges(EdgeType edge_type, EdgeIdType edge_num, std::shared_ptr<Tensor> *out) { return Status::OK(); }

Status Graph::GetAllNeighbors(const std::vector<NodeIdType> &node_list, NodeType neighbor_type,
                              std::shared_ptr<Tensor> *out) {
  if (node_list.empty()) {
    RETURN_STATUS_UNEXPECTED("Input node_list is empty.");
  }
  if (node_type_map_.find(neighbor_type) == node_type_map_.end()) {
    std::string err_msg = "Invalid neighbor type:" + std::to_string(neighbor_type);
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  std::vector<std::vector<NodeIdType>> neighbors;
  size_t max_neighbor_num = 0;
  neighbors.resize(node_list.size());
  for (size_t i = 0; i < node_list.size(); ++i) {
    auto itr = node_id_map_.find(node_list[i]);
    if (itr != node_id_map_.end()) {
      RETURN_IF_NOT_OK(itr->second->GetNeighbors(neighbor_type, -1, &neighbors[i]));
      max_neighbor_num = max_neighbor_num > neighbors[i].size() ? max_neighbor_num : neighbors[i].size();
    } else {
      std::string err_msg = "Invalid node id:" + std::to_string(node_list[i]);
      RETURN_STATUS_UNEXPECTED(err_msg);
    }
  }

  RETURN_IF_NOT_OK(ComplementVector<NodeIdType>(&neighbors, max_neighbor_num, kDefaultNodeId));
  RETURN_IF_NOT_OK(CreateTensorByVector<NodeIdType>(neighbors, DataType(DataType::DE_INT32), out));

  return Status::OK();
}

Status Graph::GetSampledNeighbor(const std::vector<NodeIdType> &node_list, const std::vector<NodeIdType> &neighbor_nums,
                                 const std::vector<NodeType> &neighbor_types, std::shared_ptr<Tensor> *out) {
  return Status::OK();
}

Status Graph::GetNegSampledNeighbor(const std::vector<NodeIdType> &node_list, NodeIdType samples_num,
                                    NodeType neg_neighbor_type, std::shared_ptr<Tensor> *out) {
  return Status::OK();
}

Status Graph::RandomWalk(const std::vector<NodeIdType> &node_list, const std::vector<NodeType> &meta_path, float p,
                         float q, NodeIdType default_node, std::shared_ptr<Tensor> *out) {
  return Status::OK();
}

Status Graph::GetNodeDefaultFeature(FeatureType feature_type, std::shared_ptr<Feature> *out_feature) {
  auto itr = default_feature_map_.find(feature_type);
  if (itr == default_feature_map_.end()) {
    std::string err_msg = "Invalid feature type:" + std::to_string(feature_type);
    RETURN_STATUS_UNEXPECTED(err_msg);
  } else {
    *out_feature = itr->second;
  }
  return Status::OK();
}

Status Graph::GetNodeFeature(const std::shared_ptr<Tensor> &nodes, const std::vector<FeatureType> &feature_types,
                             TensorRow *out) {
  if (!nodes || nodes->Size() == 0) {
    RETURN_STATUS_UNEXPECTED("Input nodes is empty");
  }
  CHECK_FAIL_RETURN_UNEXPECTED(!feature_types.empty(), "Inpude feature_types is empty");
  TensorRow tensors;
  for (auto f_type : feature_types) {
    std::shared_ptr<Feature> default_feature;
    // If no feature can be obtained, fill in the default value
    RETURN_IF_NOT_OK(GetNodeDefaultFeature(f_type, &default_feature));

    TensorShape shape(default_feature->Value()->shape());
    auto shape_vec = nodes->shape().AsVector();
    dsize_t size = std::accumulate(shape_vec.begin(), shape_vec.end(), 1, std::multiplies<dsize_t>());
    shape = shape.PrependDim(size);
    std::shared_ptr<Tensor> fea_tensor;
    RETURN_IF_NOT_OK(
      Tensor::CreateTensor(&fea_tensor, TensorImpl::kFlexible, shape, default_feature->Value()->type(), nullptr));

    dsize_t index = 0;
    for (auto node_itr = nodes->begin<NodeIdType>(); node_itr != nodes->end<NodeIdType>(); ++node_itr) {
      auto itr = node_id_map_.find(*node_itr);
      std::shared_ptr<Feature> feature;
      if (itr != node_id_map_.end()) {
        if (!itr->second->GetFeatures(f_type, &feature).IsOk()) {
          feature = default_feature;
        }
      } else {
        if (*node_itr == kDefaultNodeId) {
          feature = default_feature;
        } else {
          std::string err_msg = "Invalid node id:" + std::to_string(*node_itr);
          RETURN_STATUS_UNEXPECTED(err_msg);
        }
      }
      RETURN_IF_NOT_OK(fea_tensor->InsertTensor({index}, feature->Value()));
      index++;
    }

    TensorShape reshape(nodes->shape());
    for (auto s : default_feature->Value()->shape().AsVector()) {
      reshape = reshape.AppendDim(s);
    }
    RETURN_IF_NOT_OK(fea_tensor->Reshape(reshape));
    fea_tensor->Squeeze();
    tensors.push_back(fea_tensor);
  }
  *out = std::move(tensors);
  return Status::OK();
}

Status Graph::GetEdgeFeature(const std::shared_ptr<Tensor> &edges, const std::vector<FeatureType> &feature_types,
                             TensorRow *out) {
  return Status::OK();
}

Status Graph::Init() {
  RETURN_IF_NOT_OK(LoadNodeAndEdge());
  return Status::OK();
}

Status Graph::GetMetaInfo(std::vector<NodeMetaInfo> *node_info, std::vector<EdgeMetaInfo> *edge_info) {
  node_info->reserve(node_type_map_.size());
  for (auto node : node_type_map_) {
    NodeMetaInfo n_info;
    n_info.type = node.first;
    n_info.num = node.second.size();
    auto itr = node_feature_map_.find(node.first);
    if (itr != node_feature_map_.end()) {
      for (auto f_type : itr->second) {
        n_info.feature_type.push_back(f_type);
      }
      std::sort(n_info.feature_type.begin(), n_info.feature_type.end());
    }
    node_info->push_back(n_info);
  }

  edge_info->reserve(edge_type_map_.size());
  for (auto edge : edge_type_map_) {
    EdgeMetaInfo e_info;
    e_info.type = edge.first;
    e_info.num = edge.second.size();
    auto itr = edge_feature_map_.find(edge.first);
    if (itr != edge_feature_map_.end()) {
      for (auto f_type : itr->second) {
        e_info.feature_type.push_back(f_type);
      }
    }
    edge_info->push_back(e_info);
  }
  return Status::OK();
}

Status Graph::LoadNodeAndEdge() {
  GraphLoader gl(dataset_file_, num_workers_);
  // ask graph_loader to load everything into memory
  RETURN_IF_NOT_OK(gl.InitAndLoad());
  // get all maps
  RETURN_IF_NOT_OK(gl.GetNodesAndEdges(&node_id_map_, &edge_id_map_, &node_type_map_, &edge_type_map_,
                                       &node_feature_map_, &edge_feature_map_, &default_feature_map_));
  return Status::OK();
}

Graph::RandomWalkBase::RandomWalkBase(Graph &graph) : graph_(graph) {}

Status Graph::RandomWalkBase::Build(std::vector<NodeIdType> &node_list, NodeType node_type, int32_t num_workers,
                                    int32_t dimensions, int32_t walk_length, int32_t num_walks, float p, float q,
                                    bool weighted, bool directed) {
  node_list_ = node_list;
  node_type_ = node_type;
  num_workers_ = num_workers;
  dimensions_ = dimensions;
  walk_length_ = walk_length;
  num_walks_ = num_walks;
  p_ = p;
  q_ = q;
  weighted_ = weighted;
  directed_ = directed;
  return Status::OK();
}

std::vector<NodeIdType> Graph::RandomWalkBase::Node2vecWalk(const NodeIdType &start_node) {
  // Simulate a random walk starting from start node.
  auto walk = std::vector<NodeIdType>(start_node, 1);  // walk is an vector
  // walk simulate
  while (walk.size() < walk_length_) {
    // current node
    auto cur_node_id = walk.back();
    std::shared_ptr<Node> cur_node;
    graph_.GetNodeById(cur_node_id, &cur_node);

    // current neighbors
    std::vector<NodeIdType> cur_neighbors;
    auto find_cur_neighbours = cur_node->GetNeighbors(node_type_, dimensions_, &cur_neighbors);
    std::sort(cur_neighbors.begin(), cur_neighbors.end());

    // break if no neighbors
    if (cur_neighbors.empty()) {
      break;
    }

    // walk by the fist node, then by the previous 2 nodes
    NodeIdType prev_node_id = walk.size() == 1 ? 0 : walk[walk.size() - 2];
    auto next_node_index =
      walk.size() == 1 ? AliasDraw(alias_nodes_[cur_node_id]) : AliasDraw(alias_edges_[prev_node_id][cur_node_id]);
    NodeIdType next_node_id = cur_neighbors[next_node_index];
    walk.push_back(next_node_id);
  }
  return walk;
}

JQ Graph::RandomWalkBase::GetAliasEdge(const NodeIdType &src, const NodeIdType &dst) {
  // Get the alias edge setup lists for a given edge.
  std::shared_ptr<Node> src_node;
  graph_.GetNodeById(src, &src_node);
  std::vector<NodeIdType> src_neighbors;
  auto find_src_neighbours = src_node->GetNeighbors(node_type_, dimensions_, &src_neighbors);

  std::shared_ptr<Node> dst_node;
  graph_.GetNodeById(dst, &dst_node);
  std::vector<NodeIdType> dst_neighbors;
  auto find_dst_neighbours = dst_node->GetNeighbors(node_type_, dimensions_, &dst_neighbors);

  std::sort(dst_neighbors.begin(), dst_neighbors.end());
  std::vector<float> unnormalized_probs;
  for (const auto &dst_nbr : dst_neighbors) {
    if (dst_nbr == src) {
      unnormalized_probs.push_back(1.0 / p_);  // replace 1.0 with G[dst][dst_nbr]['weight']
      continue;
    }
    auto it = std::find(src_neighbors.begin(), src_neighbors.end(), dst_nbr);
    if (it != src_neighbors.end()) {
      // stay close, this node connect both src and dst
      unnormalized_probs.push_back(1.0);  // replace 1.0 with G[dst][dst_nbr]['weight']
    } else {
      // step far away
      unnormalized_probs.push_back(1.0 / q_);  // replace 1.0 with G[dst][dst_nbr]['weight']
    }
  }

  auto normalized_probs = Normalize<float>(unnormalized_probs);
  return AliasSetup(normalized_probs);
}

Status Graph::RandomWalkBase::PreprocessTransitionProbs() {
  // Preprocessing of transition probabilities for guiding the random walks.
  alias_nodes_ = {};
  alias_edges_ = {};
  for (const auto &node_id : node_list_) {
    // Generate alias nodes
    std::shared_ptr<Node> node;
    graph_.GetNodeById(node_id, &node);
    std::vector<NodeIdType> neighbors;
    auto find_neighbours = node->GetNeighbors(node_type_, dimensions_, &neighbors);
    std::sort(neighbors.begin(), neighbors.end());
    // [G[node][nbr]['weight'] for nbr in sorted(G.neighbors(node))]
    auto unnormalized_probs = std::vector<float>(neighbors.size(), 1.0);
    alias_nodes_[node_id] = AliasSetup(Normalize(unnormalized_probs));

    // Generate alias edges
    std::unordered_map<NodeIdType, JQ> one_alias_edge = {};
    for (const auto &nbr : neighbors) {
      one_alias_edge[nbr] = GetAliasEdge(node_id, nbr);
    }
    alias_edges_[node_id] = one_alias_edge;

    if (directed_) {
      continue;
    }

    // Generate alias edges reverse
    for (const auto &nbr : neighbors) {
      if (alias_edges_.count(nbr)) {
        auto tmp_alias_edge = alias_edges_[nbr];
        tmp_alias_edge[node_id] = GetAliasEdge(nbr, node_id);
        alias_edges_[nbr] = tmp_alias_edge;
        continue;
      }
      std::unordered_map<NodeIdType, JQ> new_alias_edge = {};
      new_alias_edge[node_id] = GetAliasEdge(nbr, node_id);
      alias_edges_[nbr] = new_alias_edge;
    }
  }
  return Status::OK();
}

JQ Graph::RandomWalkBase::AliasSetup(const std::vector<float> probs) {
  uint32_t K = probs.size();
  std::vector<int32_t> J(K, 0);
  std::vector<float> q(K, .0);
  std::vector<int32_t> smaller;
  std::vector<int32_t> larger;
  for (uint32_t kk = 0; kk < K; kk++) {
    q[kk] = probs[kk] * K;
    q[kk] < 1.0 ? smaller.push_back(kk) : larger.push_back(kk);
  }

  while ((!smaller.empty()) && (!larger.empty())) {
    uint32_t small = smaller.back();
    smaller.pop_back();
    uint32_t large = larger.back();
    larger.pop_back();
    J[small] = large;
    q[large] = q[large] + q[small] - 1.0;
    q[large] < 1.0 ? smaller.push_back(large) : larger.push_back(large);
  }
  return JQ(J, q);
}

uint32_t Graph::RandomWalkBase::AliasDraw(const JQ &jq) {
  auto J = jq.first;
  auto q = jq.second;
  uint32_t K = J.size();

  auto random_device = GetRandomDevice();
  std::uniform_real_distribution<> distribution(0.0, 1.0);

  // Geratom random integer between [0, K)
  uint32_t kk = std::floor(distribution(random_device) * K);

  if (distribution(random_device) < q[kk]) {
    return kk;
  }
  return J[kk];
}

template <typename T>
std::vector<float> Graph::RandomWalkBase::Normalize(const std::vector<T> &unnomlized_probs) {
  float sum_probs = 1.0 * std::accumulate(unnomlized_probs.begin(), unnomlized_probs.end(), 0);
  if (sum_probs <= std::numeric_limits<float>::min()) {
    sum_probs = 1.0;
  }
  std::vector<float> nomalized_probs;
  std::transform(unnomlized_probs.begin(), unnomlized_probs.end(), std::back_inserter(nomalized_probs),
                 [&](T value) -> float { return value / sum_probs; });
  return nomalized_probs;
}
}  // namespace gnn
}  // namespace dataset
}  // namespace mindspore
