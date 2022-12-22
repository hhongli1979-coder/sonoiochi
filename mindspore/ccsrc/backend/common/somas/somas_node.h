/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_NODE_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_NODE_H_

#include <memory>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "utils/hash_map.h"
#include "backend/common/somas/somas_stream.h"
#include "backend/common/somas/somas_tensor.h"
#include "backend/common/somas/somas_parameter.h"

namespace mindspore {
namespace somas {
class SomasStream;
class SomasTensor;

enum NodeType { kCommonNode, kCommunicationNode };

class SomasNode {
 public:
  using SomasStreamPtr = std::shared_ptr<SomasStream>;
  using SomasTensorPtr = std::shared_ptr<SomasTensor>;
  using SomasNodePtr = std::shared_ptr<SomasNode>;
  // Public attributes (mutated in code)
  std::string scope_full_name_;

  // node's dependency including data dependency and time dependency
  std::set<SomasNodePtr> ancestor_nodes_;
  std::set<SomasTensorPtr> tensors_;

  std::vector<SomasTensorPtr> input_tensors_;
  std::vector<SomasTensorPtr> output_tensors_;
  std::vector<SomasTensorPtr> workspace_tensors_;
  std::map<size_t, SomasParameterPtr> input_parameters_map_;

  mindspore::HashMap<int64_t, size_t> anc_stream_max_order_;

  // Constructors/Destructors
  SomasNode(size_t id, NodeType type, const SomasStreamPtr &stream) : id_(id), stream_(stream), type_(type) {}
  SomasNode(const SomasNode &) = delete;
  SomasNode &operator=(const SomasNode &) = delete;
  ~SomasNode() = default;

  // Accessors
  const size_t &GetId() const { return id_; }
  const SomasStreamPtr GetStream() const { return stream_; }
  const NodeType &GetType() const { return type_; }

  bool offload_forward_marker_{false};
  bool offload_backward_marker_{false};
  bool offload_param_marker_{false};

  static size_t forward_min;
  static size_t forward_max;
  static size_t backward_min;
  static size_t backward_max;
  static size_t param_min;
  static size_t param_max;

  /// ���� min/max(id of SwapMarkerGrad)
  /// \param node_index node id of SwapMarkerGrad
  static void UpdateBackwardOffloadMarkerIndex(size_t node_index) {
      if (node_index < backward_min) {
          backward_min = node_index;
      } else if (node_index > backward_max) {
          backward_max = node_index;
      }
  }
  /// ���� min/max(id of SwapMarker)
  /// \param node_index node id of SwapMarker
  static void UpdateForwardOffloadMarkerIndex(size_t node_index) {
      if (node_index < forward_min) {
          forward_min = node_index;
      } else if (node_index > forward_max) {
          forward_max = node_index;
      }
  }
  /// ���� min/max(id of SwapParamMarker)
  /// \param node_index node id of SwapParamMarker
  static void UpdateParamMarkerIndex(size_t node_index) {
      if (node_index < param_min) {
        param_min = node_index;
      } else if (node_index > param_max) {
        param_max = node_index;
      }
  }

  /// �ж� 1�� SomasNode �Ƿ�ǰ�� offload �ܿء�
  /// ���һ��  min(id of SwapMarker)  &lt id (of SomasNode) &lt max(id of SwapMarker)����� SomasNode �� SwapMarker�ܿء�
  /// \return
  bool IsControlledByForwardOffload() const {
      return id_ > forward_min && id_ < forward_max;
  }
  /// �ж� 1�� SomasNode �Ƿ�ǰ�� SwapParamMarker �ܿء�
  /// ���һ��  min(id of SwapParamMarker)  &lt id (of SomasNode) &lt max(id of SwapMarker)����� SomasNode �� SwapMarker�ܿء�
  /// \return
  bool IsControlledByOffloadMarker() const {
    return id_ > forward_min && id_ < backward_max;
  }
  /// �ж� 1�� SomasNode �Ƿ񱻷��� offload �ܿء�
  /// ��� 1�� SomasNode ���㣺min(id of SwapMarkerGrad)  &lt id (of SomasNode) &lt max(id of SwapMarkerGrad)��
  /// ��� SomasNode �� SwapMarkerGrad�ܿء�
  /// \return
  bool IsControlledByBackwardOffload() const {
      return id_ > backward_min && id_ < backward_max;
  }
  bool HasAdamPara(){
    return has_adam_para;
  }
  void SetHasAdamPara(bool has_adam){
    has_adam_para = has_adam;
  }

 private:
  const size_t id_{0};
  SomasStreamPtr const stream_;
  bool has_adam_para{false};
  const NodeType type_;
};
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_NODE_H_
