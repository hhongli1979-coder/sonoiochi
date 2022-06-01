/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_INCLUDE_TRANSFORM_GRAPH_IR_GRAPH_CONVERTOR_H_
#define MINDSPORE_CCSRC_INCLUDE_TRANSFORM_GRAPH_IR_GRAPH_CONVERTOR_H_

#include <cstdlib>
#include <memory>
#include <map>
#include <set>
#include <vector>
#include <string>
#include <utility>
#include <stack>
#include <fstream>
#include <sstream>

#include "include/common/utils/config_manager.h"
#include "utils/hash_map.h"
#include "utils/ms_context.h"
#include "utils/symbolic.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "include/transform/graph_ir/util.h"
#include "ir/tensor.h"
#include "transform/graph_ir/op_adapter.h"
#include "include/transform/graph_ir/op_adapter_map.h"
#include "transform/graph_ir/op_adapter_base.h"

namespace mindspore {
namespace transform {
using TensorOrderMap = std::map<std::string, std::shared_ptr<tensor::Tensor>>;
using OpAdapterPtr = std::shared_ptr<BaseOpAdapter>;
using ParamIndexMap = std::map<std::size_t, std::size_t>;
using std::dynamic_pointer_cast;
using std::endl;

std::vector<AnfNodePtr> GetOrderedCNodes(const FuncGraphPtr fg, const AnfNodePtr node = nullptr);
bool IsCaseNode(const CNodePtr node);
bool IsPartialCNode(const AnfNodePtr node);
bool IsPartialSuccNode(const AnfNodePtr node);
bool IsDynamicShapeNode(const AnfNodePtr node);
std::string GetCNodeTargetFuncName(const CNodePtr cnode);
bool IsWhileNode(const AnfNodePtr &node);

class BaseOpAdapter;
enum class GraphType { kNormal, kCond, kBody, kAfter, kBranch };
constexpr size_t kInputOffset = 2;
constexpr size_t kSwitchInputSize = 4;
constexpr size_t kSwitchBodyIndex = 2;
constexpr size_t kSwitchAfterIndex = 3;
constexpr size_t kAfterIndexInCache = 2;
class COMMON_EXPORT GraphConvertor {
 public:
  explicit GraphConvertor(const AnfGraphPtr &anf_graph) : anf_graph_(anf_graph) {
    MS_EXCEPTION_IF_NULL(anf_graph);
    training_ = anf_graph->has_flag("training");
    distribute_ = anf_graph->has_flag("broadcast_flag");
    if (anf_graph->has_flag("broadcast_flag")) {
      ConfigManager::GetInstance().set_parallel_strategy(ParallelStrategy::DISTRIBUTION);
    } else {
      ConfigManager::GetInstance().set_parallel_strategy(ParallelStrategy::ONE_DEVICE);
    }
  }

  virtual ~GraphConvertor() {}

  static void RegisterAdapter(const std::string &name, OpAdapterPtr adpt);
  static void RegisterAdapter(const std::string &name, OpAdapterPtr train_adpt, OpAdapterPtr infer_adpt);

  void DrawComputeGraph(const std::string &name) {
#ifndef ENABLE_SECURITY
    std::ofstream fout(name);
    if (!fout.is_open()) {
      MS_LOG(ERROR) << "Open file '" << name << "' failed!";
      return;
    }
    fout << compute_sout_.str();
    fout.close();
#endif
  }

  void DrawInitGraph(const std::string &name) {
#ifndef ENABLE_SECURITY
    std::ofstream fout(name);
    if (!fout.is_open()) {
      MS_LOG(ERROR) << "Open file '" << name << "' failed!";
      return;
    }
    fout << init_sout_.str();
    fout.close();
#endif
  }

  void DrawSaveCheckpointGraph(const std::string &name) {
    std::ofstream fout(name);
    if (!fout.is_open()) {
      MS_LOG(ERROR) << "Open file '" << name << "' failed!";
      return;
    }
    fout << checkpoint_sout_.str();
    fout.close();
  }

  virtual GraphConvertor &ConvertAllNode();
  virtual GraphConvertor &BuildGraph();
  virtual GraphConvertor &InitParam(const TensorOrderMap &tensors);
  virtual GraphConvertor &GenerateCheckpointGraph();
  virtual GraphConvertor &GenerateBroadcastGraph(const TensorOrderMap &tensors);
  OutHandler GetNormalOpInput(const AnfNodePtr &pred);
  void DrawOpInput(const AnfNodePtr &node, const AnfNodePtr &pred, size_t i);
  void DrawParamInitSubGraph(const std::string &name, const AnfNodePtr &it);
  template <typename GraphType>
  std::shared_ptr<GraphType> GetComputeGraph() {
    if (compute_graph_ == nullptr) {
      MS_LOG(WARNING) << "the compute graph is nullptr";
      return nullptr;
    }
    auto real_graph = dynamic_pointer_cast<GraphGen<GraphType>>(compute_graph_);
    MS_EXCEPTION_IF_NULL(real_graph);
    return real_graph->Get();
  }

  template <typename GraphType>
  std::shared_ptr<GraphType> GetInitGraph() {
    if (init_graph_ == nullptr) {
      MS_LOG(WARNING) << "the init graph is nullptr";
      return nullptr;
    }
    auto real_graph = dynamic_pointer_cast<GraphGen<GraphType>>(init_graph_);
    MS_EXCEPTION_IF_NULL(real_graph);
    return real_graph->Get();
  }

  template <typename GraphType>
  std::shared_ptr<GraphType> GetSaveCheckpointGraph() {
    if (save_ckp_graph_ == nullptr) {
      MS_LOG(WARNING) << "the save checkpoint graph is nullptr";
      return nullptr;
    }
    auto real_graph = dynamic_pointer_cast<GraphGen<GraphType>>(save_ckp_graph_);
    MS_EXCEPTION_IF_NULL(real_graph);
    return real_graph->Get();
  }

  template <typename GraphType>
  std::shared_ptr<GraphType> GetBroadcastGraph() {
    if (broadcast_graph_ == nullptr) {
      MS_LOG(WARNING) << "the broadcast graph is nullptr";
      return nullptr;
    }
    auto real_graph = dynamic_pointer_cast<GraphGen<GraphType>>(broadcast_graph_);
    MS_EXCEPTION_IF_NULL(real_graph);
    return real_graph->Get();
  }

  static OpAdapterPtr FindAdapter(const std::string &op_name, bool train = false);
  static OpAdapterPtr FindAdapter(AnfNodePtr node, bool train = false);
  int ErrCode() const { return static_cast<int>(error_); }

  bool is_training() const { return training_; }
  void set_training(bool is_training) { training_ = is_training; }

 protected:
  std::ostringstream compute_sout_;
  std::ostringstream init_sout_;
  std::ostringstream checkpoint_sout_;
  std::ostringstream restore_checkpoint_sout_;
  mindspore::HashMap<AnfNodePtr, std::string> op_draw_name_;
  std::map<std::string, std::string> param_format_;

  AnfNodePtr TraceTupleGetItem(const CNodePtr &node, uint64_t *index);
  AnfNodePtr TraceMakeTuple(const CNodePtr &node, uint64_t index);
  AnfNodePtr TraceDepend(const CNodePtr &node);
  OutHandler TraceRealOp(AnfNodePtr node);
  OutHandler GetHandler(const AnfNodePtr &node);
  OutHandler GetHandler(const AnfNodePtr &node, const std::stack<uint64_t> &index_stack, const AnfNodePtr &draw_index);
  virtual BaseOpPtr Convert(AnfNodePtr node);
  virtual BaseOpPtr ConvertCNode(CNodePtr node);
  std::vector<BaseOpPtr> ConvertDependNode(AnfNodePtr node);
  AnfNodePtr GetRealOpNode(AnfNodePtr node);
  AnfNodePtr GetRealOpForMakeTuple(const AnfNodePtr &node, const AnfNodePtr &make_tuple, int64_t index);
  virtual BaseOpPtr ConvertParameter(AnfNodePtr node);
  virtual Status TryConvertValueNodeToMultiConst(const ValueNodePtr node);
  virtual BaseOpPtr ConvertValueNode(ValueNodePtr node);

  void SaveParamFormat(CNodePtr node);
  void GetCaseNodeInput(const CNodePtr node, const CNodePtr input_node);
  void ConvertTupleGetItem(const CNodePtr node);
  void ConvertMakeTuple(const CNodePtr node);
  void ConvertTopK(const CNodePtr node);
  void ConvertResizeBilinear(const FuncGraphPtr anf_graph);
  void ConvertTile(const FuncGraphPtr anf_graph);
  virtual void ConvertReshape(const CNodePtr node) {}
  virtual void ConvertConv2D(const CNodePtr node) {}
  AnfNodePtr CreateCast(const AnfNodePtr &input, const TypePtr &dst_type) const;

  std::vector<int64_t> CastToInt(const ValuePtr &value);
  bool CheckCNode(const std::string &name, const CNodePtr node);
  virtual void TraceOutput(AnfNodePtr node);
  void TraceOutputFromParameter(const AnfNodePtr &anf_out);
  void TraceOutputFromTupleGetItem(const AnfNodePtr &anf_out);
  void SetNodeInput(AnfNodePtr node);
  virtual void SetOpInput(const OpAdapterPtr &adpt, const CNodePtr &node);
  virtual void SetOpControlInput(const AnfNodePtr &node) {}
  virtual void UpdateOpDesc(AnfNodePtr node);
  virtual void SetSubgraph(const AnfNodePtr &node);
  void ProcessSubgraph(const AnfNodePtr &node, const std::vector<AnfNodePtr> &inputs);
  void BuildSaveCheckpointGraph();
  void DrawCNode(const CNodePtr node, const OpAdapterPtr adpt);
  BaseOpPtr ToOperatorPtr(const AnfNodePtr &node);
  bool IsSourceEdgeNode(const AnfNodePtr &node);
  bool IsControlEdgeNode(const AnfNodePtr &node);
  void AddEdgeForLoad(const AnfNodePtr &node);
  void AddEdgeToCache(const AnfNodePtr &src, const AnfNodePtr &dest);
  void FindDestOps(const AnfNodePtr &node, const std::shared_ptr<std::vector<AnfNodePtr>> &node_list, bool top);
  AnfNodePtr ParseLoadInput(const CNodePtr &cnode);
  void AutoMonadSetControlInput(const AnfNodePtr &node);
  void AutoMonadCollectInput(const AnfNodePtr &node);
  virtual void AutoMonadSetInput(const AnfNodePtr &node) {}
  virtual void SetTupleOpInput(const OpAdapterPtr &adpt, const CNodePtr &node, const AnfNodePtr &pred,
                               const BaseOpPtr &src, int index);
  virtual void UpdateTupleOutCache() {}
  virtual AnfNodePtr TransformConstOp(const CNodePtr &node, AnfNodePtr pred);
  AnfNodePtr GetRealInputNode(const CNodePtr &node, const AnfNodePtr &input);
  virtual void AddGraphConstInput(const BaseOpPtr &op);

  void CacheWhileGraph(const CNodePtr &cnode);
  void SetParamIndexMap(const std::vector<AnfNodePtr> &graphs);
  void GetWhileUsedInputIndex(const std::vector<AnfNodePtr> &graphs);
  virtual void ConvertWhileNode(const CNodePtr &node);
  virtual void GetCallNodeInputs(const CNodePtr &node);
  bool IsSubGraph() const { return graph_type_ == GraphType::kCond || graph_type_ == GraphType::kBody; }
  bool IsAfterGraph() const { return graph_type_ == GraphType::kAfter; }
  bool IsNormalGraph() const { return graph_type_ == GraphType::kNormal; }
  bool IsBranchGraph() const { return graph_type_ == GraphType::kBranch; }
  AnfNodePtr GetPred();

  std::shared_ptr<AnfGraph> anf_graph_{nullptr};
  BaseGraphPtr compute_graph_{nullptr};
  BaseGraphPtr init_graph_{nullptr};
  BaseGraphPtr save_ckp_graph_{nullptr};
  BaseGraphPtr restore_ckp_graph_{nullptr};
  BaseGraphPtr broadcast_graph_{nullptr};
  mindspore::HashMap<AnfNodePtr, BaseGraphPtr> branches_map_;
  mindspore::HashMap<AnfNodePtr, BaseOpPtr> op_cache_;
  mindspore::HashMap<AnfNodePtr, std::vector<ControlEdge>> control_edge_cache_;
  mindspore::HashMap<AnfNodePtr, std::vector<AnfNodePtr>> monad_control_edge_cache_;
  /* record "tuple_getitem"<->"out_handler" mapping */
  mindspore::HashMap<AnfNodePtr, OutHandler> out_handle_cache_;
  /* record "make_tuple"<->"out_handler vector" mapping */
  mindspore::HashMap<AnfNodePtr, std::shared_ptr<std::vector<OutHandler>>> tuple_out_handle_cache_;
  mindspore::HashMap<AnfNodePtr, std::shared_ptr<std::vector<AnfNodePtr>>> case_input_handle_cache_;
  mindspore::HashMap<std::string, AnfNodePtr> params_;
  mindspore::HashMap<std::string, BaseOpPtr> vars_;
  std::vector<std::pair<BaseOpPtr, std::string>> graph_outputs_;
  std::vector<AnfNodePtr> graph_anf_outputs_;
  std::vector<AnfNodePtr> inputs_;
  Status error_ = SUCCESS;
  bool training_ = false;
  bool distribute_ = false;
  bool use_inputs_ = false;
  GraphType graph_type_ = GraphType::kNormal;

  AnfNodePtr while_cond_node_ = nullptr;
  mindspore::HashMap<AnfNodePtr, std::vector<AnfNodePtr>> while_graph_cache_;

  ParamIndexMap body_cond_map_;
  ParamIndexMap after_cond_map_;
  ParamIndexMap prev_after_cond_map_;

  size_t case_call_input_size_ = 0;
  std::set<size_t> while_used_input_index_;
  std::set<size_t> prev_while_used_input_index_;
  mindspore::HashMap<size_t, BaseOpPtr> subgraph_input_cache_;
  CNodePtr cur_while_node_ = nullptr;
  AnfNodePtr call_node_in_while_body_ = nullptr;
  mindspore::HashMap<size_t, OutHandler> bypass_node_prev_handle_cache_;
  mindspore::HashMap<size_t, OutHandler> bypass_node_handle_cache_;
  mindspore::HashMap<AnfNodePtr, std::shared_ptr<std::vector<OutHandler>>> while_output_handle_cache_;
  mindspore::HashMap<size_t, size_t> prev_cond_to_while_out_index_;
  AnfNodePtr prev_while_node_ = nullptr;
  size_t prev_while_node_out_size_ = 0;
  mindspore::HashMap<AnfNodePtr, std::shared_ptr<std::vector<OutHandler>>> call_input_handle_cache_;
  mindspore::HashMap<AnfNodePtr, std::shared_ptr<std::vector<BaseGraphPtr>>> while_dfgraph_cache_;
};
}  // namespace transform
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_INCLUDE_TRANSFORM_GRAPH_IR_GRAPH_CONVERTOR_H_
