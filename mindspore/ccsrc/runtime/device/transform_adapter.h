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
#include "include/transform/graph_ir/convert.h"
#include "include/transform/graph_ir/df_graph_manager.h"
#include "include/transform/graph_ir/graph_runner.h"
#include "include/transform/graph_ir/graph_builder.h"
#include "include/transform/graph_ir/op_adapter_map.h"
#include "include/transform/graph_ir/util.h"
#include "include/transform/graph_ir/types.h"
#include "graph/tensor.h"
#include "external/ge/ge_api.h"
namespace mindspore {
namespace transform_adapter {
// utils
ORIGIN_METHOD(GetDataTypeSize, size_t, const transform::MeDataType &);
ORIGIN_METHOD(ConvertDataType, ge::DataType, const transform::MeDataType &);
ORIGIN_METHOD(ConvertGeTensors, void, const std::vector<transform::GeTensorPtr> &, const std::vector<ShapeVector> &,
              std::vector<transform::MeTensorPtr> *);
ORIGIN_METHOD(ConvertGeTensor, void, const transform::GeTensorPtr &, const std::vector<ShapeVector> &,
              transform::MeTensorPtr *);
ORIGIN_METHOD(ConvertSingleGeTensor, void, const transform::GeTensorPtr &, transform::MeTensorPtr *);
ORIGIN_METHOD(ConvertInputTensors, void, const std::vector<transform::MeTensorPtr> &, const std::string &,
              std::vector<transform::GeTensorPtr> *);
ORIGIN_METHOD(ConvertGeTensorsNoDim, void, const std::vector<GeTensorPtr> &, std::vector<transform::MeTensorPtr> *);

// df_graph_manger
ORIGIN_METHOD(ClearGraph, void);
ORIGIN_METHOD(EraseAnfGraph, void);
ORIGIN_METHOD(DeleteGeSession, void);
ORIGIN_METHOD(DeleteGraphRunner, void);
ORIGIN_METHOD(GetGeSession, void, std::shared_ptr<ge::Session> *);
ORIGIN_METHOD(GetGraphByName, void, const std::string &, transform::DfGraphWrapperPtr *);
ORIGIN_METHOD(GetGraphRunner, void);
ORIGIN_METHOD(GetAnfGraph, void, uint32_t, transform::AnfGraphPtr *);
ORIGIN_METHOD(SetAnfGraph, void, const std::string &, const transform::AnfGraphPtr &);
ORIGIN_METHOD(SetGraphRunner, void, const std::shared_ptr<transform::GraphRunner> &);
ORIGIN_METHOD(AddGraph, transform::Status, const std::string &, const transform::DfGraphPtr &,
              const transform::OptionMap &);
ORIGIN_METHOD(SetGeSession, void, const std::shared_ptr<ge::Session> &);

// convert
ORIGIN_METHOD(InitConvert, void, mindspore::transform::AnfGraphPtr &, mindspore::transform::DfGraphConvertorPtr *);
// ORIGIN_METHOD(GetInitGraph, void, const transform::DfGraphConvertorPtr &, mindspore::transform::DfGraphPtr *);
// ORIGIN_METHOD(GetComputeGraph, void, const transform::DfGraphConvertorPtr &, mindspore::transform::DfGraphPtr *);
// ORIGIN_METHOD(GetBroadcastGraph, void, const transform::DfGraphConvertorPtr &, mindspore::transform::DfGraphPtr *);
// ORIGIN_METHOD(BuildGraph, void, const transform::DfGraphConvertorPtr &, mindspore::transform::DfGraphConvertorPtr *);
// ORIGIN_METHOD(ConvertAllNode, void, const transform::DfGraphConvertorPtr &,
//               mindspore::transform::DfGraphConvertorPtr *);
//
// ORIGIN_METHOD(GetSaveCheckpointGraph, void, const transform::DfGraphConvertorPtr &, mindspore::transform::DfGraphPtr
// *);
//
// ORIGIN_METHOD(GenerateCheckpointGraph, void, const transform::DfGraphConvertorPtr &,
//               mindspore::transform::DfGraphConvertorPtr *);
//
// ORIGIN_METHOD(InitParam, void, const mindspore::transform::DfGraphConvertorPtr &, const transform::TensorOrderMap &);
//
// ORIGIN_METHOD(GenerateBroadcastGraph, void, const mindspore::transform::DfGraphConvertorPtr &,
//               const transform::TensorOrderMap &);

ORIGIN_METHOD(FindAdapter, void, const std::string &, transform::OpAdapterPtr *, bool train);

// graph_builder
ORIGIN_METHOD(BuildDatasetGraph, transform::Status, const DatasetGraphParam &, const std::string &);
// graph_runner
ORIGIN_METHOD(NewSession, void, const transform::SessionOptions &, transform::GeSessionPtr *);
ORIGIN_METHOD(GraphRunner, void, const transform::GraphRunnerOptions &, std::shared_ptr<transform::GraphRunner> *);

ORIGIN_METHOD(get, void, mindspore::HashMap<std::string, std::shared_ptr<transform::OpAdapterDesc>> *);

class BACKEND_EXPORT TransFormAdapter {
 public:
  static TransFormAdapter &GetInstance();
  // utils
  size_t GetDataTypeSize(const transform::MeDataType &type);
  ge::DataType ConvertDataType(const transform::MeDataType &type);
  transform::MeTensorPtr ConvertGeTensor(const transform::GeTensorPtr &ge_tensors);
  transform::MeTensorPtr ConvertGeTensor(const transform::GeTensorPtr &ge_tensors,
                                         const std::vector<ShapeVector> &request_dims);
  std::vector<transform::MeTensorPtr> ConvertGeTensors(const std::vector<transform::GeTensorPtr> &ge_tensors,
                                                       const std::vector<ShapeVector> &request_dims);
  std::vector<transform::MeTensorPtr> ConvertGeTensors(const std::vector<transform::GeTensorPtr> &ge_tensors);

  std::vector<transform::GeTensorPtr> ConvertInputTensors(const std::vector<transform::MeTensorPtr> &me_tensors,
                                                          const std::string &format);

  // df_graph_manger
  void ClearGraph();
  void EraseAnfGraph();
  void DeleteGeSession();
  void DeleteGraphRunner();
  std::shared_ptr<ge::Session> GetGeSession();
  transform::DfGraphWrapperPtr GetGraphByName(const std::string &name);
  std::shared_ptr<transform::GraphRunner> GetGraphRunner();
  transform::AnfGraphPtr GetAnfGraph(uint32_t graph_id);
  void SetAnfGraph(const std::string &name, const transform::AnfGraphPtr &anf_graph_ptr);
  void SetGraphRunner(const std::shared_ptr<transform::GraphRunner> &graph_runner_ptr);
  transform::Status AddGraph(const std::string &name, const transform::DfGraphPtr &graph,
                             const transform::OptionMap &options = {});
  void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr);
  // graph_builder
  transform::Status BuildDatasetGraph(const DatasetGraphParam &param, const std::string &phase = "dataset");
  // graph_runner
  std::shared_ptr<ge::Session> NewSession(const transform::SessionOptions &sess_options);
  std::shared_ptr<transform::GraphRunner> GraphRunner(const transform::GraphRunnerOptions &options);
  //
  mindspore::HashMap<std::string, std::shared_ptr<transform::OpAdapterDesc>> get();
  // convert
  transform::DfGraphConvertorPtr InitConvert(const transform::AnfGraphPtr &anf_graph);
  transform::DfGraphPtr GetInitGraph();
  transform::DfGraphPtr GetComputeGraph();
  transform::DfGraphPtr GetBroadcastGraph();
  transform::DfGraphConvertor BuildGraph();
  transform::DfGraphConvertor ConvertAllNode();
  transform::DfGraphPtr GetSaveCheckpointGraph();
  transform::DfGraphConvertor GenerateCheckpointGraph();
  void InitParam(const transform::TensorOrderMap &tensors);
  void GenerateBroadcastGraph(const transform::TensorOrderMap &tensors);
  transform::OpAdapterPtr FindAdapter(const std::string &op_name, bool train = false);

 private:
  TransFormAdapter() = default;
  ~TransFormAdapter() = default;
  void InitAllHandle();
  void InitPlugin();
  static bool init_;
  void *handle_ = nullptr;
  transform::DfGraphConvertorPtr convert_ = nullptr;
  // utils
  GetDataTypeSizeFunObj get_data_type_size_ = nullptr;
  ConvertDataTypeFunObj convert_data_type_ = nullptr;
  ConvertGeTensorsFunObj convert_ge_tensors_ = nullptr;
  ConvertGeTensorFunObj convert_ge_tensor_ = nullptr;
  ConvertGeTensorsNoDimFunObj convert_ge_tensors_no_dim_ - nullptr;
  ConvertSingleGeTensorFunObj convert_single_ge_tensor_ = nullptr;
  ConvertInputTensorsFunObj convert_input_tensors_ = nullptr;
  // df_graph_manger
  ClearGraphFunObj clear_graph_ = nullptr;
  EraseAnfGraphFunObj erase_anf_graph_ = nullptr;
  DeleteGeSessionFunObj delete_ge_session_ = nullptr;
  DeleteGraphRunnerFunObj delete_graph_runner_ = nullptr;
  GetGeSessionFunObj get_ge_session_ = nullptr;
  GetGraphByNameFunObj get_graph_by_name_ = nullptr;
  GetGraphRunnerFunObj get_graph_runner_ = nullptr;
  GetAnfGraphFunObj get_anf_graph_ = nullptr;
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
  InitConvertFunObj init_convert_ = nullptr;
  //  GetInitGraphFunObj get_init_graph_ = nullptr;
  //  GetComputeGraphFunObj get_compute_graph_ = nullptr;
  //  GetBroadcastGraphFunObj get_broadcast_graph_ = nullptr;
  //  BuildGraphFunObj build_graph_ = nullptr;
  //  ConvertAllNodeFunObj convert_all_node_ = nullptr;
  //  GetSaveCheckpointGraphFunObj get_save_checkpoint_ = nullptr;
  //  GenerateCheckpointGraphFunObj generate_checkpoint_graph_ = nullptr;
  //  InitParamFunObj init_param_ = nullptr;
  //  GenerateBroadcastGraphFunObj generate_broadcast_graph_ = nullptr;
  FindAdapterFunObj find_adapter_ = nullptr;
  getFunObj get_ = nullptr;
};

}  // namespace transform_adapter
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
