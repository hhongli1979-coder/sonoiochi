/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
#include "utils/hash_map.h"
#include "ir/anf.h"
#include "ir/dtype.h"
#include "ir/tensor.h"
#include "utils/dlopen_macro.h"
#include "include/common/visible.h"
#include "include/backend/visible.h"
#include "ir/dtype/type_id.h"
#include "include/common/utils/config_manager.h"
#include "graph/tensor.h"
#include "external/ge/ge_api.h"
namespace mindspore {
namespace transform_adapter {
using GeDataType = ge::DataType;
using DfGraph = ge::Graph;
using DfGraphPtr = std::shared_ptr<DfGraph>;
using AnfGraphPtr = FuncGraphPtr;
using MeDataType = mindspore::TypeId;
using GeTensor = ge::Tensor;
using GeTensorPtr = std::shared_ptr<GeTensor>;
using MeTensor = mindspore::tensor::Tensor;
using MeTensorPtr = std::shared_ptr<MeTensor>;
using SessionOptions = std::map<std::string, std::string>;
using TensorOrderMap = std::map<std::string, std::shared_ptr<tensor::Tensor>>;
using DfGraphConvertor = mindspore::transform::DfGraphConvertor;
using OpAdapterDesc = mindspore::transform::OpAdapterDesc;
using BaseOpAdapter = mindspore::transform::BaseOpAdapter;
using GraphRunner mindspore::transform::GraphRunner;
using OpAdapterPtr = std::shared_ptr<BaseOpAdapter>;
using GraphRunnerOptions = mindspore::transform::GraphRunnerOptions;
enum Status : int { SUCCESS = 0, FAILED, INVALID_ARGUMENT, ALREADY_EXISTS, NOT_FOUND };
using OptionMap = std::map<std::string, std::string>;
using DfGraphWrapperPtr = std::shared_ptr<mindspore::transform::DfGraphWrapper>;

// utils
ORIGIN_METHOD(GetDataTypeSize, size_t, const MeDataType &);
ORIGIN_METHOD(ConvertDataType, GeDataType, const MeDataType &);
ORIGIN_METHOD(ConvertGeTensors, std::vector<MeTensorPtr>, const std::vector<GeTensorPtr> &,
              const std::vector<ShapeVector> &);
ORIGIN_METHOD(ConvertInputTensors, std::vector<GeTensorPtr>, const std::vector<MeTensorPtr> &, const std::string &);

// convert
ORIGIN_METHOD(GetInitGraph, DfGraphPtr);
ORIGIN_METHOD(GetComputeGraph, DfGraphPtr);
ORIGIN_METHOD(GetBroadcastGraph, DfGraphPtr);
ORIGIN_METHOD(BuildGraph, DfGraphConvertor &);
ORIGIN_METHOD(ConvertAllNode, DfGraphConvertor &);
ORIGIN_METHOD(GetSaveCheckpointGraph, DfGraphPtr);
ORIGIN_METHOD(GenerateCheckpointGraph, DfGraphConvertor &);
ORIGIN_METHOD(InitParam, DfGraphConvertor &, const TensorOrderMap &);
ORIGIN_METHOD(GenerateBroadcastGraph, DfGraphConvertor &, const TensorOrderMap);
ORIGIN_METHOD(FindAdapter, OpAdapterPtr, const std::string &, bool train);
// df_graph_manger
ORIGIN_METHOD(ClearGraph, void);
ORIGIN_METHOD(EraseAnfGraph, void);
ORIGIN_METHOD(DeleteGeSession, void);
ORIGIN_METHOD(DeleteGraphRunner, void);
ORIGIN_METHOD(GetGeSession, std::shared_ptr<ge::Session>);
ORIGIN_METHOD(GetGraphByName, DfGraphWrapperPtr, const std::string &);
ORIGIN_METHOD(GetGraphRunner, std::shared_ptr<GraphRunner>);
ORIGIN_METHOD(SetAnfGraph, void, const std::string &, const AnfGraphPtr &);
ORIGIN_METHOD(SetGraphRunner, void, const std::shared_ptr<GraphRunner> &);
ORIGIN_METHOD(AddGraph, Status, const std::string &, const DfGraphPtr &, const OptionMap &);
ORIGIN_METHOD(SetGeSession, void, const std::shared_ptr<ge::Session> &);

// graph_builder
ORIGIN_METHOD(BuildDatasetGraph, Status, const DatasetGraphParam &, const std::string &);
// graph_runner
ORIGIN_METHOD(NewSession, std::shared_ptr<ge::Session>, const SessionOptions &);
ORIGIN_METHOD(GraphRunner, std::shared_ptr<GraphRunner>, const GraphRunnerOptions &);

ORIGIN_METHOD(get, mindspore::HashMap<std::string, std::shared_ptr<OpAdapterDesc>> &);

class BACKEND_EXPORT TransFormAdapter {
 public:
  static TransFormAdapter &GetInstance();
  // utils
  size_t GetDataTypeSize(const MeDataType &type);
  GeDataType ConvertDataType(const MeDataType &type);
  std::vector<MeTensorPtr> ConvertGeTensors(const std::vector<GeTensorPtr> &ge_tensors,
                                            const std::vector<ShapeVector> &request_dims);
  std::vector<GeTensorPtr> ConvertInputTensors(const std::vector<MeTensorPtr> &me_tensors, const std::string &format);

  // df_graph_manger
  void ClearGraph();
  void EraseAnfGraph();
  void DeleteGeSession();
  void DeleteGraphRunner();
  std::shared_ptr<ge::Session> GetGeSession();
  DfGraphWrapperPtr GetGraphByName(const std::string &name);
  std::shared_ptr<GraphRunner> GetGraphRunner();
  void SetAnfGraph(const std::string &name, const AnfGraphPtr &anf_graph_ptr);
  void SetGraphRunner(const std::shared_ptr<GraphRunner> &graph_runner_ptr);
  Status AddGraph(const std::string &name, const DfGraphPtr &graph, const OptionMap &options = {});
  void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr);
  // graph_builder
  Status BuildDatasetGraph(const DatasetGraphParam &param, const std::string &phase = "dataset");
  // graph_runner
  std::shared_ptr<ge::Session> NewSession(const SessionOptions &sess_options);
  std::shared_ptr<GraphRunner> GraphRunner(const GraphRunnerOptions &options);
  //
  mindspore::HashMap<std::string, std::shared_ptr<OpAdapterDesc>> &get();
  // convert
  DfGraphPtr GetInitGraph();
  DfGraphPtr GetComputeGraph();
  DfGraphPtr GetBroadcastGraph();
  DfGraphConvertor &BuildGraph();
  DfGraphConvertor &ConvertAllNode();
  DfGraphPtr &GetSaveCheckpointGraph();
  DfGraphConvertor &GenerateCheckpointGraph();
  DfGraphConvertor &InitParam(const TensorOrderMap &tensors);
  DfGraphConvertor &GenerateBroadcastGraph(const TensorOrderMap &tensors);
  OpAdapterPtr FindAdapter(const std::string &op_name, bool train = false);

 private:
  TransFormAdapter() = default;
  ~TransFormAdapter() = default;
  void InitAllHandle();
  void InitPlugin();
  static bool init_;
  void *handle_ = nullptr;
  // utils
  GetDataTypeSizeFunObj get_data_type_size_ = nullptr;
  ConvertDataTypeFunObj convert_data_type_ = nullptr;
  ConvertGeTensorsFunObj convert_ge_tensors_ = nullptr;
  ConvertInputTensorsFunObj convert_input_tensors_ = nullptr;
  // df_graph_manger
  ClearGraphFunObj clear_graph_ = nullptr;
  EraseAnfGraphFunObj erase_anf_graph_ = nullptr;
  DeleteGeSessionFunObj delete_ge_session_ = nullptr;
  DeleteGraphRunnerFunObj delete_graph_runner_ = nullptr;
  GetGeSessionFunObj get_ge_session_ = nullptr;
  GetGraphByNameFunObj get_graph_by_name_ = nullptr;
  GetGraphRunnerFunObj get_graph_runner_ = nullptr;
  SetAnfGraphFunObj set_anf_graph_ = nullptr;
  SetGraphRunnerFunObj set_graph_runner_ = nullptr;
  AddGraphFunObj add_graph_ = nullptr;
  SetGeSessionFunObj set_ge_session_ = nullptr;
  // graph_builder
  BuildDatasetGraphFunObj build_dataset_graph_ = nullptr;
  // graph_runner
  NewSessionFunObj new_session_ = nullptr;
  GraphRunnerFunObj graph_runner_ = nullptr;
  // convert
  GetInitGraphFunObj get_init_graph_ = nullptr;
  GetComputeGraphFunObj get_compute_graph_ = nullptr;
  GetBroadcastGraphFunObj get_broadcast_graph_ = nullptr;
  BuildGraphFunObj build_graph_ = nullptr;
  ConvertAllNodeFunObj convert_all_node_ = nullptr;
  GetSaveCheckpointGraphFunObj get_save_checkpoint_ = nullptr;
  GenerateCheckpointGraphFunObj generate_checkpoint_graph_ = nullptr;
  InitParamFunObj init_param_ = nullptr;
  GenerateBroadcastGraphFunObj generate_broadcast_graph_ = nullptr;
  FindAdapterFunObj find_adapter_ = nullptr;
  getFunObj get_ = nullptr;
};

}  // namespace transform_adapter
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
