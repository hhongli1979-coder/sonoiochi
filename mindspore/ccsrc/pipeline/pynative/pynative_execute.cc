/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/jit/debug/trace.h"
#include "pybind_api/pybind_patch.h"
#include "include/common/utils/config_manager.h"
#include "include/common/pybind_api/api_register.h"
#include "frontend/optimizer/ad/grad.h"
#include "pipeline/jit/pass.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pynative/op_compiler.h"
#include "ir/cell.h"

//////////////////////////////////////////////
#include "include/common/utils/convert_utils_py.h"
#include "ir/tensor.h"
#include "backend/common/optimizer/helper.h"
#include "abstract/ops/infer_functions.h"
#include "ops/export_infer.h"

static int64_t GetTimeX(void) {
   struct timeval t;
   gettimeofday(&t, NULL);
   return t.tv_sec * 1000000.0 + t.tv_usec;
}

namespace mindspore::pynative {
using namespace mindspore::tensor;

class TracedNode {
 public:
  TracedNode() = default;
  ~TracedNode() = default;
  ValuePtr value;
  bool is_waiting{false};
};
using TracedNodePtr = std::shared_ptr<TracedNode>;

class TaskHandler {
 public:
  using Task = std::function<bool()>;
  void EnTask(const Task &data) {
    std::unique_lock<std::mutex> lock(mutex_);
    tasks_.emplace_back(data);
  }
  void RunLoop() {
    while (true) {
      bool task_empty = false;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        task_empty = tasks_.empty();
        if (!task_empty) {
          std::swap(tasks_, exe_tasks_);
        }
      }
      if (task_empty) {
        std::this_thread::yield();
        continue;
      }
      for (auto &task : exe_tasks_) {
        if (!task()) {
          return;
        }
      }
      exe_tasks_.clear();
    }
  }
 private:
  std::vector<Task> exe_tasks_;
  std::vector<Task> tasks_;
  std::mutex mutex_;
};

class TraceExecutor {
 public:
  /**********  copy from expander/infer.cc start ****************/
  using R = abstract::PrimitiveEvalImplMap::mapped_type;
  // this map will be removed soon since it's just a quick fix, some core/ops implemented the infer already but
  // did not register them into core/ops infer map.
  const abstract::PrimitiveEvalImplMap unreg_infer_map = {
    {prim::kPrimFastGelu, R{ops::FastGeLUInfer, nullptr, true}},
    {prim::kPrimFastGeluGrad, R{ops::FastGeLUGradInfer, nullptr, true}},
    {prim::kPrimGelu, R{ops::GeLUInfer, nullptr, true}},
    {prim::kPrimHardSwish, R{ops::HSwishInfer, nullptr, true}},
    {prim::kPrimLarsV2Update, R{ops::LARSUpdateInfer, nullptr, true}},
    {prim::kPrimLogSoftmaxV2, R{ops::LogSoftmaxInfer, nullptr, true}},
    {prim::kPrimRelu6Grad, R{ops::ReLU6GradInferFunc, nullptr, true}},
    {prim::kPrimSelu, R{ops::SeLUInfer, nullptr, true}},
    {prim::kPrimGeluGrad, R{ops::GeLUGradInfer, nullptr, true}},
    {prim::kPrimIou, R{ops::IouInferFunc, nullptr, true}},
    {prim::kPrimArgMin, R{ops::ArgminV2Infer, nullptr, true}},
    {prim::kPrimCeluV2, R{ops::CeLUInfer, nullptr, true}},
    {prim::kPrimCumsum, R{ops::CumSumInfer, nullptr, true}},
    {prim::kPrimDropOutDoMask, R{ops::DropoutDoMaskInfer, nullptr, true}},
    {prim::kPrimGatherV2, R{ops::GatherInfer, nullptr, true}},
    {prim::kPrimHardSwishGrad, R{ops::HSwishGradInfer, nullptr, true}},
    {prim::kPrimPRelu, R{ops::PReLUInfer, nullptr, true}},
    {prim::kPrimRelu, R{ops::ReLUInferFunc, nullptr, true}},
    {prim::kPrimResizeBilinearV2Grad, R{ops::ResizeBilinearGradInfer, nullptr, true}},
    {prim::kPrimSigmoidCrossEntropyWithLogitsV2, R{ops::BCEWithLogitsLossInfer, nullptr, true}},
    {prim::kPrimSoftmaxV2, R{ops::SoftmaxInfer, nullptr, true}},
    {prim::kPrimCast, R{abstract::InferImplCast, nullptr, true}},            // remove when Cast core/ops infer ready
    {prim::kPrimBroadcast, R{abstract::InferImplBroadcast, nullptr, true}},  // remove when Broadcast core/ops infer ready
    {prim::kPrimAllGather, R{abstract::InferImplAllGather, nullptr, true}},  // remove when AllGather core/ops infer ready
    {prim::kPrimConcatOffset,
    R{abstract::InferImplConcatOffset, nullptr, true}},  // remove when ConcatOffset core/ops infer ready
    {prim::kPrimTransData, R{abstract::InferImplTransData, nullptr, true}},
    {prim::kPrimAdamApplyOne, R{abstract::InferImplAdamApplyOne, nullptr, true}},
    {prim::kPrimAdamApplyOneWithDecay, R{abstract::InferImplAdamApplyOneWithDecay, nullptr, true}},
  };
  /**********  copy from expander/infer.cc end ****************/

  /**********  copy from pynative_utils.cc/DataConvert start ****************/
  // void PlantTensorTupleToVector(const FrontendOpRunInfoPtr &op_run_info, const ValueSequencePtr &value_seq,
  //                                         const PrimitivePtr &op_prim/*, size_t index*/) {
  //   MS_EXCEPTION_IF_NULL(op_run_info);
  //   MS_EXCEPTION_IF_NULL(value_seq);
  //   MS_EXCEPTION_IF_NULL(op_prim);
  //   for (const auto &v : value_seq->value()) {
  //     if (!v->isa<tensor::Tensor>()) {
  //       MS_LOG(EXCEPTION) << "The input object is not a tensor!";
  //     }
  //     int64_t tensor_mask = kParameterDataTensorMask;
  //     auto tensor = v->cast<tensor::TensorPtr>();
  //     MS_EXCEPTION_IF_NULL(tensor);
  //     if (tensor->is_parameter()) {
  //       tensor_mask = kParameterWeightTensorMask;
  //     }
  //     (void)op_run_info->base_op_run_info.input_tensor.emplace_back(tensor);
  //     (void)op_run_info->base_op_run_info.input_mask.emplace_back(tensor_mask);
  //   }
    // if (op_prim->HasAttr(kAttrDynInputSizes)) {
    //   int64_t elem_size = SizeToLong(value_seq->size());
    //   auto dyn_v = GetValue<const std::vector<int64_t>>(op_prim->GetAttr(kAttrDynInputSizes));
    //   if (dyn_v.size() != op_run_info->input_size) {
    //     for (size_t i = dyn_v.size(); i < index; ++i) {
    //       (void)dyn_v.emplace_back(-1);
    //     }
    //     (void)dyn_v.emplace_back(elem_size);
    //     (void)op_prim->set_attr(kAttrDynInputSizes, MakeValue(dyn_v));
    //   } else {
    //     if (dyn_v[index] != elem_size) {
    //       dyn_v[index] = elem_size;
    //       op_prim->set_attr(kAttrDynInputSizes, MakeValue(dyn_v));
    //     }
    //   }
    // } else {
    //   std::vector<int64_t> dyn_v;
    //   for (size_t i = 0; i < index; ++i) {
    //     (void)dyn_v.emplace_back(-1);
    //   }
    //   (void)dyn_v.emplace_back(SizeToLong(value_seq->size()));
    //   op_prim->set_attr(kAttrDynInputSizes, MakeValue(dyn_v));
    // }
  // }
  void ConvertValueTupleToTensor(BaseOpRunInfo &op_run_info,
                                              const ValueSequencePtr &value_seq) {
    MS_EXCEPTION_IF_NULL(value_seq);
    ValueTuplePtr value_tuple;
    if (value_seq->isa<ValueList>()) {
      value_tuple = std::make_shared<ValueTuple>(value_seq->value());
    } else {
      value_tuple = value_seq->cast<ValueTuplePtr>();
    }
    MS_EXCEPTION_IF_NULL(value_tuple);
    auto tensor_ptr = opt::CreateTupleTensor(value_tuple);
    MS_EXCEPTION_IF_NULL(tensor_ptr);
    (void)op_run_info.input_tensor.emplace_back(tensor_ptr);
  }

  void ConvertTupleValueToTensor(BaseOpRunInfo &op_run_info, const ValueSequencePtr &value_seq,
                                              const PrimitivePtr &op_prim) {
    MS_EXCEPTION_IF_NULL(value_seq);
    MS_EXCEPTION_IF_NULL(op_prim);

    const auto &tuple_inputs = value_seq->value();
    if (tuple_inputs.empty()) {
      std::vector<int64_t> axis = {};
      (void)op_run_info.input_tensor.emplace_back(std::make_shared<tensor::Tensor>(axis, kInt64));
      (void)op_run_info.input_mask.emplace_back(kValueNodeTensorMask);
      return;
    }
    if (tuple_inputs[0]->isa<tensor::Tensor>()) {
      int64_t tensor_mask = kParameterDataTensorMask;
      auto tensor = tuple_inputs[0]->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(tensor);
      if (tensor->is_parameter()) {
        tensor_mask = kParameterWeightTensorMask;
      }
      (void)op_run_info.input_tensor.emplace_back(tensor);
      (void)op_run_info.input_mask.emplace_back(tensor_mask);
      // PlantTensorTupleToVector(op_run_info, value_seq, op_prim);
    } else {
      ConvertValueTupleToTensor(op_run_info, value_seq);
      (void)op_run_info.input_mask.emplace_back(kValueNodeTensorMask);
    }
  }

  void ConvertValueToTensor(BaseOpRunInfo &op_run_info, const ValuePtr &v,
                                        const PrimitivePtr &op_prim) {
    MS_EXCEPTION_IF_NULL(v);
    MS_EXCEPTION_IF_NULL(op_prim);
    tensor::TensorPtr tensor_ptr = nullptr;
    int64_t tensor_mask = kParameterDataTensorMask;
    if (v->isa<tensor::Tensor>()) {
      tensor_ptr = v->cast<tensor::TensorPtr>();
      if (tensor_ptr->is_parameter()) {
        tensor_mask = kParameterWeightTensorMask;
      }
    } else if (v->isa<FloatImm>()) {
      double input_value = v->cast<FP32ImmPtr>()->value();
      tensor_ptr = std::make_shared<tensor::Tensor>(input_value, kFloat32);
      tensor_mask = kValueNodeTensorMask;
    } else if (v->isa<BoolImm>()) {
      tensor_ptr = std::make_shared<tensor::Tensor>(v->cast<BoolImmPtr>()->value(), kBool);
      tensor_mask = kValueNodeTensorMask;
    } else if (v->isa<IntegerImm>()) {
      int64_t input = v->cast<Int64ImmPtr>()->value();
      if (op_prim->name() == prim::kPrimCSRReduceSum->name()) {
        op_prim->set_attr("axis", MakeValue(input));
        return;
      }
      tensor_ptr = std::make_shared<tensor::Tensor>(input, kInt64);
      tensor_mask = kValueNodeTensorMask;
    } else if (v->isa<Type>()) {
      int64_t type_id = v->cast<TypePtr>()->type_id();
      tensor_ptr = std::make_shared<tensor::Tensor>(type_id, kInt64);
      tensor_ptr->set_user_data(kTensorValueIsType, v);
      tensor_mask = kValueNodeTensorMask;
    } else if (v->isa<StringImm>()) {
      auto value_string = GetValue<std::string>(v);
      const ShapeVector shape = {1, SizeToLong(value_string.size())};
      tensor_ptr = std::make_shared<tensor::Tensor>(kObjectTypeString, shape, value_string.data(), value_string.size());
      tensor_mask = kValueNodeTensorMask;
    } else if (v->isa<ValueSequence>()) {
      ConvertTupleValueToTensor(op_run_info, v->cast<ValueSequencePtr>(), op_prim);
      return;
    } else if (v->isa<None>() || v->isa<Monad>()) {
      return;
    } else {
      MS_LOG(EXCEPTION) << "Run op inputs type is invalid!";
    }
    MS_EXCEPTION_IF_NULL(tensor_ptr);
    (void)op_run_info.input_tensor.emplace_back(tensor_ptr);
    (void)op_run_info.input_mask.emplace_back(tensor_mask);
  }
  /**********  copy from pynative_utils.cc/DataConvert end ****************/

  /**********  copy from do_infer.cc start ****************/
  ValuePtr GetInferValueFromAbstract(const AbstractBasePtr &abs) {
    MS_EXCEPTION_IF_NULL(abs);
    if (abs->isa<abstract::AbstractTensor>()) {
      return abs->cast<abstract::AbstractTensorPtr>()->BuildValue();
    } else if (abs->isa<abstract::AbstractSlice>()) {
      return abs->cast<abstract::AbstractSlicePtr>()->BuildValue();
    } else if (abs->isa<abstract::AbstractScalar>() || abs->isa<abstract::AbstractType>()) {
      return abs->BuildValue();
    } else if (abs->isa<abstract::AbstractTuple>()) {
      auto tuple_abs = abs->cast<abstract::AbstractTuplePtr>();
      const auto &value = tuple_abs->BuildValue();
      MS_EXCEPTION_IF_NULL(value);
      if (value->isa<AnyValue>()) {
        return value;
      }
      return tuple_abs->ElementsBuildValue<ValueTuple>();
    } else if (abs->isa<abstract::AbstractList>()) {
      auto list_abs = abs->cast<abstract::AbstractListPtr>();
      const auto &value = list_abs->BuildValue();
      if (value->isa<AnyValue>()) {
        return value;
      }
      return list_abs->ElementsBuildValue<ValueList>();
    } else if (abs->isa<abstract::AbstractRowTensor>()) {
      return abs->cast<abstract::AbstractRowTensorPtr>()->BuildValue();
    } else if (abs->isa<abstract::AbstractCOOTensor>()) {
      return abs->cast<abstract::AbstractCOOTensorPtr>()->BuildValue();
    } else if (abs->isa<abstract::AbstractCSRTensor>()) {
      return abs->cast<abstract::AbstractCSRTensorPtr>()->BuildValue();
    } else if (abs->isa<abstract::AbstractMapTensor>()) {
      return kAnyValue;
    } else {
      MS_LOG(DEBUG) << "Unsupported abstract type for primitive, the abs is " << abs->ToString();
      return kAnyValue;
    }
  }
  /**********  copy from do_infer.cc end ****************/

  /**********  copy from prim.cc start ****************/
  mindspore::HashMap<std::string, std::vector<int>> prims_transparent_pass_sequence{
  {prim::kReturn, std::vector({0})},       {prim::kDepend, std::vector({0})},     {prim::kidentity, std::vector({0})},
  {prim::kMakeTuple, std::vector({-1})},   {prim::kMakeList, std::vector({-1})},  {prim::kListAppend, std::vector({0})},
  {prim::kTupleGetItem, std::vector({0})}, {prim::kListGetItem, std::vector({0})}};

  void CheckSequenceArgumentForCppPrimitive(const PrimitivePtr &prim, const AbstractBasePtrList &args) {
    // To check tuple/list operations with a white list of Python primitive.
    MS_EXCEPTION_IF_NULL(prim);
    auto iter = prims_transparent_pass_sequence.find(prim->name());
    if (iter == prims_transparent_pass_sequence.end()) {
      // The primitive use all elements of each argument.
      for (size_t i = 0; i < args.size(); ++i) {
        MS_EXCEPTION_IF_NULL(args[i]);
        if (args[i]->isa<abstract::AbstractSequence>()) {
          MS_LOG(DEBUG) << "Primitive \'" << prim->name() << "\' is consuming tuple/list arguments[" << i
                        << "]: " << args[i]->ToString();
          SetSequenceElementsUseFlagsRecursively(args[i], true);
        }
      }
      return;
    }

    // It's transparent pass primitive or using partial elements primitive.
    auto index_list = iter->second;
    if (index_list.empty()) {
      MS_LOG(EXCEPTION) << "The primitive list should not be empty for " << prim->name();
    }
    // Ignore all arguments, no need checking if AbstractSequence.
    if (index_list[0] == -1) {
      return;
    }
    // Check the specific arguments index.
    for (size_t i = 0; i < args.size(); ++i) {
      if (!args[i]->isa<abstract::AbstractSequence>()) {
        continue;
      }
      if (std::find(index_list.begin(), index_list.end(), i) == index_list.end()) {
        // For current tuple/list argument, it's not a primitive of total transparent pass or partial element use.
        MS_LOG(DEBUG) << "Primitive \'" << prim->name() << "\' is consuming specific tuple/list arguments[" << i
                      << "]: " << args[i]->ToString();
        SetSequenceElementsUseFlagsRecursively(args[i], true);
      }
    }
  }

  void CheckSequenceArgumentForPythonPrimitive(const PrimitivePtr &prim, const AbstractBasePtrList &args) {
    MS_EXCEPTION_IF_NULL(prim);
    // Consider all primitive implemented python infer() real use the tuple/list arguments.
    for (size_t i = 0; i < args.size(); ++i) {
      if (args[i]->isa<abstract::AbstractSequence>()) {
        MS_EXCEPTION_IF_NULL(args[i]);
        MS_LOG(DEBUG) << "Primitive \'" << prim->name() << "\' is consuming tuple/list arguments[" << i
                      << "]: " << args[i]->ToString();
        SetSequenceElementsUseFlagsRecursively(args[i], true);
      }
    }
  }
  // size_t GetAbstractMonadNum(const AbstractBasePtrList &args) {
  //   size_t num = 0;
  //   for (auto &arg : args) {
  //     if (arg->isa<abstract::AbstractMonad>()) {
  //       ++num;
  //     }
  //   }
  //   return num;
  // }
  py::tuple PreparePyInputs(const PrimitivePyPtr &, const AbstractBasePtrList &args) {
    // The monad parameter is defined at the end of the parameter and needs to be ignored
    std::size_t size_args = args.size() - GetAbstractMonadNum(args);
    py::tuple py_args(size_args);
    for (size_t i = 0; i < size_args; i++) {
      auto arg_i = (args)[i];
      py_args[i] = ConvertAbstractToPython(arg_i);
    }
    return py_args;
  }
  /**********  copy from prim.cc end ****************/

  struct EmitInfo {
    PrimitivePyAdapterPtr adapter;
    std::vector<std::pair<TracedNodePtr, ValuePtr>> inputs;
    TracedNodePtr output;
  };

  TraceExecutor() {
    time_log_ = (common::GetEnv("MS_DEV_TIME_LOG") == "on");
    async_run_ = (common::GetEnv("MS_DEV_ASYNC_RUN") == "on");
    emit_thread_ = std::make_shared<std::thread>(&TaskHandler::RunLoop, &emit_handler_);
    auto ms_context = MsContext::GetInstance();
    auto device_target = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    backend_ = std::make_shared<compile::MindRTBackend>("ms", device_target, device_id);
    // std::cout<<"entry executor"<<std::endl;
  }
  ~TraceExecutor() {
    emit_handler_.EnTask([this]() -> bool { return false; });
    emit_thread_->join();
    // std::cout<<"exit executor"<<std::endl;
  }

  void RunOp(const std::shared_ptr<EmitInfo> &info, PrimitivePtr prim, AbstractBasePtr abs) {
    /*
    struct BaseOpRunInfo {
      bool has_dynamic_output = false;
      bool is_mixed_precision_cast = false;
      bool lazy_build = false;
      bool use_dynamic_shape_process = false;
      std::string op_name; //x
      std::string next_op_name;  // DoAutoCast
      std::string graph_info; //x
      std::string device_target = "Unknown"; //x
      size_t next_input_index = 0; //DoAutoCast
      std::vector<tensor::TensorPtr> input_tensor; //x
      std::vector<int64_t> input_mask; //x
      AbstractBasePtr abstract; //x
    }; */
    // std::cout << info->adapter->name() << " RunOp\n";

    BaseOpRunInfo base_info;
    base_info.use_dynamic_shape_process = true;
    base_info.op_name = info->adapter->name();
    base_info.device_target = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    base_info.abstract = abs;
    base_info.lazy_build = async_run_;
    std::ostringstream graph_buf;
    graph_buf<<base_info.op_name<<"_";
    for (auto &input: info->inputs) {
      auto val = input.first ? input.first->value : input.second;
      ConvertValueToTensor(base_info, val, prim);
      auto tensor = base_info.input_tensor.back();
      if (tensor->base_shape_ptr() != nullptr) {
        graph_buf << tensor->base_shape_ptr()->ToString();
      } else {
        graph_buf << tensor->shape();
      }
      graph_buf << tensor->data_type();
      // In the case of the same shape, but dtype and format are inconsistent
      auto tensor_addr = tensor->device_address();
      if (tensor_addr != nullptr) {
        auto p_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor_addr);
        MS_EXCEPTION_IF_NULL(p_address);
        graph_buf << p_address->type_id();
        graph_buf << p_address->format();
      }
    }
    base_info.graph_info = graph_buf.str();
    // std::cout << ">>>> Exec op " << base_info.op_name << " graph info " << base_info.graph_info << "\n";
    auto run_info = std::make_shared<BackendOpRunInfo>(base_info, prim.get(), true, false);
    VectorRef output; 
    // std::cout << base_info.op_name << " BackendRunOp\n";
    backend_->RunOp(run_info, &output);
    auto result = PyNativeAlgo::DataConvert::BaseRefToValue(output[0]);
    MS_EXCEPTION_IF_NULL(result);
    {
      std::unique_lock<std::mutex> lock(output_mutex_);
      info->output->value = result;
      if (info->output->is_waiting) {
        output_cond_var_.notify_all();
      }
    }
  }

  py::object Emit(const py::object &prim, const py::list &args) {
    auto info = std::make_shared<EmitInfo>();
    info->adapter = py::cast<PrimitivePyAdapterPtr>(prim);
    info->output = std::make_shared<TracedNode>();
    for (size_t i = 0; i < args.size(); ++i) {
      if (py::isinstance<TracedNode>(args[i])) {
        TracedNodePtr node = py::cast<TracedNodePtr>(args[i]);
        info->inputs.emplace_back(std::make_pair(node, nullptr));
      } else if (py::isinstance<py::tuple>(args[i]) || py::isinstance<py::list>(args[i])) {
        auto p_list = py::cast<py::tuple>(args[i]);
        ValuePtrList todo_values;
        for (size_t j = 0; j < p_list.size(); ++j) {
          if (py::isinstance<TracedNode>(p_list[j])) {
            auto vn = py::cast<TracedNodePtr>(p_list[j]);
            todo_values.push_back(vn->value);
          } else {
            ValuePtr value = PyNativeAlgo::DataConvert::PyObjToValue(p_list[j]);
            todo_values.push_back(value);
          }
        }
        ValuePtr value = std::make_shared<ValueTuple>(todo_values);
        info->inputs.emplace_back(std::make_pair(nullptr, value));
      } else {
        ValuePtr value = PyNativeAlgo::DataConvert::PyObjToValue(args[i]);
        info->inputs.emplace_back(std::make_pair(nullptr, value));
      }
    }
    emit_handler_.EnTask([info, this]() -> bool {
      auto start = GetTimeX();
      auto op_name = info->adapter->name();
      // std::cout << op_name << " EnTask\n";
      auto &attrs = info->adapter->attrs_;
      const auto &op_primc_fns = ops::OpPrimCRegister::GetInstance().GetPrimCMap();
      const auto iter = op_primc_fns.find(op_name);
      PrimitivePtr prim = nullptr;
      if (iter == op_primc_fns.end()) {
        prim = std::make_shared<ops::PrimitiveC>(op_name);
        prim->SetAttrs(attrs);
      } else {
        prim = iter->second();
        if (!attrs.empty()) {
          for (auto &[k, v] : attrs) {
            prim->set_attr(k, v);
          }
        }
      }
      AbstractBasePtrList input_abs;
      for (auto &input: info->inputs) {
        auto input_value = input.first ? input.first->value : input.second;
        if (input_value->isa<ValueSequence>()) {
          auto tuple_value = input_value->cast<ValueSequencePtr>();
          size_t tuple_value_size = tuple_value->size();
          abstract::AbstractBasePtrList abs_list(tuple_value_size);
          for (size_t i = 0; i < tuple_value_size; ++i) {
            const auto &item = tuple_value->value()[i];
            abs_list[i] = item->ToAbstract();
          }
          // Create output abstract by value type.
          AbstractBasePtr abs;
          if (input_value->isa<ValueTuple>()) {
            abs = std::make_shared<abstract::AbstractTuple>(abs_list);
          } else {
            abs = std::make_shared<abstract::AbstractList>(abs_list);
          }
          input_abs.emplace_back(abs);
          // std::cout << "Input push back tuple abs " << abs->ToString() << "\n";
        } else {
          // std::cout << "Input push back normal abs " << input_value->ToAbstract()->ToString() << "\n";
          input_abs.emplace_back(input_value->ToAbstract());
        }
      }
      // CheckSequenceArgumentForCppPrimitive(prim, input_abs);

      // MS_EXCEPTION_IF_NULL(prim);
      // prim->BeginRecordAddAttr();
      // std::cout << "Op " << op_name << " infer input: " << mindspore::ToString(input_abs);
      // auto eval_ret = EvalOnePrim(prim, input_abs);
      // MS_EXCEPTION_IF_NULL(eval_ret);
      // prim->EndRecordAddAttr();
      // AbstractBasePtr out_abs = eval_ret->abstract();
      // MS_EXCEPTION_IF_NULL(out_abs);
      // std::cout << "Op " << op_name << " infer result: " << out_abs->ToString();


      AbstractBasePtr out_abs = nullptr;
      // std::cout << "prim->prim_type() = " << prim->prim_type() << "\n";
      if (prim->prim_type() == PrimType::kPrimTypePyCheck || op_name == "Fill") {
        // std::cout << "Prim " << prim->name() << "EvalPyCheckPrim!!!\n";
        auto prim_py = dyn_cast<PrimitivePy>(prim);
        if (prim_py == nullptr) {
          MS_LOG(EXCEPTION) << "The primitive with type 'kPrimTypePyCheck' should be a python primitive.";
        }
        auto input_attrs = prim_py->attrs();
        prim_py->BeginRecordAddAttr();
        auto py_args = PreparePyInputs(prim_py, input_abs);
        // Call checking method '__check__' for subclass of 'PrimitiveWithCheck'.
        prim_py->RunCheck(py_args);
        auto found = abstract::GetPrimitiveInferImpl(prim);
        if (found.has_value()) {
          auto infer = found.value();
          out_abs = infer.InferShapeAndType(nullptr, prim_py, input_abs);
        } else {
          auto iter = unreg_infer_map.find(prim);
          if (iter != unreg_infer_map.end()) {
            auto infer = iter->second;
            out_abs = infer.InferShapeAndType(nullptr, prim_py, input_abs);
          }
        }
        prim_py->EndRecordAddAttr();
      } else {
        auto found = abstract::GetPrimitiveInferImpl(prim);
        if (found.has_value()) {
          auto infer = found.value();
          out_abs = infer.InferShapeAndType(nullptr, prim, input_abs);

        } else {
          auto iter = unreg_infer_map.find(prim);
          if (iter != unreg_infer_map.end()) {
            auto infer = iter->second;
            out_abs = infer.InferShapeAndType(nullptr, prim, input_abs);
          }
        }
      }
      MS_EXCEPTION_IF_NULL(out_abs);
      auto infer_value = GetInferValueFromAbstract(out_abs);

      // std::cout << op_name << " output is " << infer_value->ToString() << "\n";
      if (!infer_value->isa<AnyValue>()) {
        auto result = PyNativeAlgo::DataConvert::BaseRefToValue(infer_value);
        // std::cout << op_name << " Get output by constant folding! res = " << result->ToString() << "\n";
        info->output->value = result;
        if (info->output->is_waiting) {
          output_cond_var_.notify_all();
        }
        return true;
      }

      this->RunOp(info, prim, out_abs);
      if (time_log_) {
        auto end = GetTimeX();
        std::cout<<"forward: "<<end-start<<", "<<start<<"->"<<end<<std::endl;
      }
      return true;
    });
    return py::cast(info->output);
  }

  py::object Get(const py::object &node) {
    TracedNodePtr t_node = py::cast<TracedNodePtr>(node);
    std::unique_lock<std::mutex> lock(output_mutex_);
    if (!t_node->value) {
      t_node->is_waiting = true;
      output_cond_var_.wait(lock, [&t_node]{ return bool(t_node->value);});
    }
    return ValueToPyData(t_node->value);
  }

 private:
  std::shared_ptr<std::thread> emit_thread_;
  TaskHandler emit_handler_;
  std::shared_ptr<compile::MindRTBackend> backend_;
  std::condition_variable output_cond_var_;
  std::mutex output_mutex_;
  bool time_log_{false};
  bool async_run_{false};
};

void RegPyTraceExecutor(const py::module *m) {
  (void)py::class_<TracedNode, std::shared_ptr<TracedNode>>(*m, "TracedNode");

  (void)py::class_<TraceExecutor, std::shared_ptr<TraceExecutor>>(*m, "TraceExecutor")
    .def(py::init([]() { return std::make_shared<TraceExecutor>(); }))
    .def("emit", &TraceExecutor::Emit, "Emit a op")
    .def("get", &TraceExecutor::Get, "Get result");
}
} //namespace mindspore::pynative
///////////////////////////////////////////

namespace mindspore::pynative {
std::shared_ptr<PyNativeExecutor> PyNativeExecutor::executor_ = nullptr;
ForwardExecutorPtr PyNativeExecutor::forward_executor_ = nullptr;
GradExecutorPtr PyNativeExecutor::grad_executor_ = nullptr;
std::mutex PyNativeExecutor::instance_lock_;

namespace {
template <typename T, typename... Args>
T PyNativeExecutorTry(const std::function<T(const Args &...)> &method, const Args &... args) {
  const auto &inst = PyNativeExecutor::GetInstance();
  MS_EXCEPTION_IF_NULL(inst);
  MS_EXCEPTION_IF_NULL(method);
  try {
    return method(args...);
  } catch (const py::error_already_set &ex) {
    // print function call stack info before release
    std::ostringstream oss;
    trace::TraceGraphEval();
    trace::GetEvalStackInfo(oss);
    // call py::print to output function call stack to STDOUT, in case of output the log to file, the user can see
    // these info from screen, no need to open log file to find these info
    py::print(oss.str());
    MS_LOG(ERROR) << oss.str();
    inst->ClearRes();
    // re-throw this exception to Python interpreter to handle it
    throw(py::error_already_set(ex));
  } catch (const py::index_error &ex) {
    inst->ClearRes();
    throw py::index_error(ex);
  } catch (const py::value_error &ex) {
    inst->ClearRes();
    throw py::value_error(ex);
  } catch (const py::type_error &ex) {
    inst->ClearRes();
    throw py::type_error(ex);
  } catch (const py::name_error &ex) {
    inst->ClearRes();
    throw py::name_error(ex);
  } catch (const std::exception &ex) {
    inst->ClearRes();
    // re-throw this exception to Python interpreter to handle it
    throw(std::runtime_error(ex.what()));
  } catch (...) {
    inst->ClearRes();
#ifndef _MSC_VER
    auto exception_type = abi::__cxa_current_exception_type();
    MS_EXCEPTION_IF_NULL(exception_type);
    std::string ex_name(exception_type->name());
    MS_LOG(EXCEPTION) << "Error occurred when compile graph. Exception name: " << ex_name;
#else
    MS_LOG(EXCEPTION) << "Error occurred when compile graph.";
#endif
  }
}
}  // namespace

py::object PyNativeExecutor::RealRunOp(const py::args &args) const {
  FrontendOpRunInfoPtr op_run_info = forward_executor()->GenerateOpRunInfo(args);
  PyNativeExecutorTry(forward_executor()->RunOpS, op_run_info);
  if (PyGILState_Check() == 0) {
    py::gil_scoped_acquire acquire;
    return PyNativeAlgo::DataConvert::ValueToPyObj(op_run_info->out_value);
  } else {
    return PyNativeAlgo::DataConvert::ValueToPyObj(op_run_info->out_value);
  }
}

py::object PyNativeExecutor::CallConstantFolding(const py::args &args) const {
  return forward_executor()->infer_operation()->CallConstantFolding(args);
}

void PyNativeExecutor::set_py_exe_path(const py::object &py_exe_path) const {
  if (!py::isinstance<py::str>(py_exe_path)) {
    MS_LOG(EXCEPTION) << "Failed, py_exe_path input is not a str";
  }
  const auto &py_exe_path_s = py_exe_path.cast<std::string>();
  auto ms_context = MsContext::GetInstance();
  ms_context->set_param<std::string>(MS_CTX_PYTHON_EXE_PATH, py_exe_path_s);
}

void PyNativeExecutor::set_kernel_build_server_dir(const py::object &kernel_build_server_dir) const {
  if (!py::isinstance<py::str>(kernel_build_server_dir)) {
    MS_LOG(EXCEPTION) << "Failed, kernel_build_server_dir input is not a str";
  }
  const auto &kernel_build_server_dir_s = kernel_build_server_dir.cast<std::string>();
  auto ms_context = MsContext::GetInstance();
  ms_context->set_param<std::string>(MS_CTX_KERNEL_BUILD_SERVER_DIR, kernel_build_server_dir_s);
}

void PyNativeExecutor::ClearRes() const {
  runtime::OpExecutor::GetInstance().Reset();
  pynative::OpCompiler::GetInstance().ClearAllCache();

  // Maybe exit in runop step
  auto ms_context = MsContext::GetInstance();
  if (ms_context != nullptr) {
    ms_context->set_param<bool>(MS_CTX_ENABLE_PYNATIVE_INFER, false);
  }
  ConfigManager::GetInstance().ResetIterNum();
  if (forward_executor_ != nullptr) {
    forward_executor_->ClearRes();
  }
  if (grad_executor_ != nullptr) {
    grad_executor_->ClearRes();
  }
  ad::CleanRes();
  pipeline::ReclaimOptimizer();
  MS_LOG(DEBUG) << "Clear all res";
}

void PyNativeExecutor::Init() {
  MS_LOG(DEBUG) << "Init PyNativeExecutor";
  forward_executor_ = std::make_shared<ForwardExecutor>();
  forward_executor_->Init();
  grad_executor_ = std::make_shared<GradExecutor>(forward_executor_);
  forward_executor_->set_grad_executor(grad_executor_);
}

void PyNativeExecutor::Sync() const { forward_executor()->Sync(); }

void PyNativeExecutor::SetHookChanged(const py::object &cell) const {
  if (!py::isinstance<Cell>(cell)) {
    MS_LOG(EXCEPTION) << "The 'set_hook_changed' function is only supported on Cell object!";
  }
  grad_executor()->SetHookChanged(cell);
}

void PyNativeExecutor::set_graph_phase(const std::string &graph_phase) const {
  grad_executor()->ms_function()->set_graph_phase(graph_phase);
}

bool PyNativeExecutor::grad_flag() const { return grad_executor()->grad_flag(); }

void PyNativeExecutor::set_grad_flag(bool flag) const { grad_executor()->set_grad_flag(flag); }

py::object PyNativeExecutor::CheckAlreadyRun(const prim::GradOperationPtr &grad, const py::object &obj,
                                             const py::object &grad_hash_id, const py::args &args) const {
  return grad_executor()->CheckAlreadyRun(grad, obj, grad_hash_id, args);
}

void PyNativeExecutor::NewGraph(const py::object &obj, const py::args &args) const {
  forward_executor()->ProcessBeforeNewGraph(obj, args);

  if (!grad_flag()) {
    MS_LOG(DEBUG) << "Grad flag is false";
    return;
  }
  PyNativeExecutorTry(grad_executor()->InitGraph, obj, args);
}

void PyNativeExecutor::EndGraph(const py::object &obj, const py::object &out, const py::args &args) const {
  bool is_cell = py::isinstance<Cell>(obj);
  forward_executor()->ProcessBeforeEndGraph(obj, is_cell);

  if (!grad_flag()) {
    MS_LOG(DEBUG) << "Grad flag is false";
    return;
  }
  PyNativeExecutorTry(grad_executor()->LinkGraph, obj, out, args);
  forward_executor()->ProcessAfterEndGraph(obj, is_cell);
}

py::object PyNativeExecutor::Run() const {
  const auto &ret = PyNativeExecutorTry(grad_executor()->RunGraph);
  return ret;
}

void PyNativeExecutor::GradNet(const prim::GradOperationPtr &grad, const py::object &cell, const py::object &weights,
                               const py::object &grad_position, const py::args &args) const {
  PyNativeExecutorTry(grad_executor()->GradGraph, grad, cell, weights, grad_position, args);
}

py::object PyNativeExecutor::GradMsFunction(const py::object &out, const py::args &args) const {
  const auto &ret = grad_executor()->ms_function()->GradMsFunction(out, args);
  return ret;
}

void PyNativeExecutor::SetLazyBuild(bool enable) const { forward_executor()->set_lazy_build(enable); }

bool PyNativeExecutor::IsFirstCell() const { return forward_executor()->IsFirstCell(); }

void PyNativeExecutor::SetMsFunctionCompileStatus(bool is_compiling) const {
  forward_executor()->set_is_ms_function_compiling(is_compiling);
}

void PyNativeExecutor::SetDynamicInput(const py::object &cell, const py::args &args) const {
  grad_executor()->set_use_dynamic_shape_process(true);
  MS_LOG(DEBUG) << "Set dynamic shape by set inputs";
}

void RegPyNativeExecutor(const py::module *m) {
  (void)py::class_<PyNativeExecutor, std::shared_ptr<PyNativeExecutor>>(*m, "PyNativeExecutor_")
    .def_static("get_instance", &PyNativeExecutor::GetInstance, "PyNativeExecutor get_instance.")
    .def("is_first_cell", &PyNativeExecutor::IsFirstCell, "check if the first cell.")
    .def("new_graph", &PyNativeExecutor::NewGraph, "pynative new a graph.")
    .def("end_graph", &PyNativeExecutor::EndGraph, "pynative end a graph.")
    .def("check_run", &PyNativeExecutor::CheckAlreadyRun, "pynative check graph run before.")
    .def("grad_ms_function", &PyNativeExecutor::GradMsFunction, "pynative grad for ms_function.")
    .def("grad_net", &PyNativeExecutor::GradNet, "pynative grad graph.")
    .def("clear_res", &PyNativeExecutor::ClearRes, "pynative clear exception res.")
    .def("sync", &PyNativeExecutor::Sync, "pynative sync stream.")
    .def("set_lazy_build", &PyNativeExecutor::SetLazyBuild, "pynative build kernel async")
    .def("__call__", &PyNativeExecutor::Run, "pynative executor run grad graph.")
    .def("set_graph_phase", &PyNativeExecutor::set_graph_phase, "pynative set graph phase")
    .def("grad_flag", &PyNativeExecutor::grad_flag, "pynative grad flag")
    .def("set_hook_changed", &PyNativeExecutor::SetHookChanged, "set pynative hook changed")
    .def("set_grad_flag", &PyNativeExecutor::set_grad_flag, py::arg("flag") = py::bool_(false),
         "Executor set grad flag.")
    .def("set_dynamic_input", &PyNativeExecutor::SetDynamicInput, "set dynamic input")
    .def("set_py_exe_path", &PyNativeExecutor::set_py_exe_path, py::arg("py_exe_path") = py::str(""),
         "set python executable path.")
    .def("set_kernel_build_server_dir", &PyNativeExecutor::set_kernel_build_server_dir,
         py::arg("kernel_build_server_dir") = py::str(""), "set kernel build server directory path.")
    .def("set_ms_function_compile_status", &PyNativeExecutor::SetMsFunctionCompileStatus,
         "set ms_funciton compile status.")
    .def("real_run_op", &PyNativeExecutor::RealRunOp, "Run op pynatively.")
    .def("constant_folding", &PyNativeExecutor::CallConstantFolding, "Call Constant Folding Primitive");

  RegPyTraceExecutor(m);
}
}  // namespace mindspore::pynative
