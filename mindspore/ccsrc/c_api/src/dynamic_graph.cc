/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "c_api/include/dynamic_graph.h"
#include "c_api/src/helper.h"
#include "c_api/src/common.h"
#include "c_api/src/utils.h"
#include "abstract/dshape.h"
#include "pipeline/pynative/base.h"
#include "pipeline/pynative/forward/forward.h"
#include "pipeline/pynative/pynative_utils.h"
#include "ops/core_ops.h"
#include "pybind_api/gil_scoped_long_running.h"

std::shared_ptr<InnerOpInfo> GenerateInnerInfo(ResMgrHandle res_mgr, const char *op_type, TensorHandle const inputs[],
                                               size_t input_num, size_t output_num, const DynamicOpInfo &extra_info) {
  MS_EXCEPTION_IF_NULL(op_type);
  MS_EXCEPTION_IF_NULL(inputs);
  std::vector<ValuePtr> src_inputs{};
  std::vector<ShapeVector> out_shapes{};
  std::vector<DataTypeC> out_dtypes{};
  std::vector<std::pair<std::string, ValuePtr>> attrs_pair{};
  for (size_t i = 0; i < input_num; i++) {
    auto input = GetSrcPtr<ValuePtr>(res_mgr, inputs[i]);
    if (input == nullptr) {
      MS_LOG(EXCEPTION) << "Invalid input. Index: " << i;
    }
    (void)src_inputs.emplace_back(input);
  }
  if (extra_info.output_shapes != nullptr && extra_info.output_dtypes != nullptr) {
    for (size_t i = 0; i < output_num; i++) {
      MS_EXCEPTION_IF_NULL(extra_info.output_dims);
      size_t dim = extra_info.output_dims[i];
      ShapeVector out_shape{};
      MS_EXCEPTION_IF_NULL(extra_info.output_shapes[i]);
      for (size_t j = 0; j < dim; j++) {
        (void)out_shape.emplace_back(extra_info.output_shapes[i][j]);
      }
      (void)out_shapes.emplace_back(out_shape);
      (void)out_dtypes.emplace_back(extra_info.output_dtypes[i]);
    }
  }
  for (size_t i = 0; i < extra_info.attr_num; i++) {
    MS_EXCEPTION_IF_NULL(extra_info.attr_names[i]);
    auto value = GetSrcPtr<ValuePtr>(res_mgr, extra_info.attr_values[i]);
    if (value == nullptr) {
      MS_LOG(ERROR) << "Get attribute's source pointer failed, attribute index: " << i;
    }
    (void)attrs_pair.emplace_back(std::make_pair(extra_info.attr_names[i], value));
  }
  return std::make_shared<InnerOpInfo>(op_type, src_inputs, out_shapes, out_dtypes, attrs_pair);
}

STATUS CheckExtraInfo(const DynamicOpInfo &extra_info) {
  MS_ERROR_IF_TRUE_W_RET_N_LOG(extra_info.attr_num < 0, RET_ERROR, "The attr_num must be non-zero!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(
    extra_info.attr_num == 0 && (extra_info.attr_names != nullptr || extra_info.attr_values != nullptr), RET_ERROR,
    "The attr_name and attr_values must be nullptr if attr_num is 0!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(
    extra_info.attr_num != 0 && (extra_info.attr_names == nullptr || extra_info.attr_values == nullptr), RET_ERROR,
    "The attr_name and attr_values must be specified if attr_num is non-negative!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(extra_info.output_dims != 0 && extra_info.output_shapes == nullptr, RET_ERROR,
                               "The output_shapes must be not nullptr if output_dims is non-zero!");
  return RET_OK;
}

STATUS OpRunInfoSetInputs(ResMgrHandle res_mgr, TensorHandle const inputs[], size_t input_num,
                          FrontendOpRunInfoPtr op_run_info) {
  auto prim = op_run_info->op_prim;
  MS_EXCEPTION_IF_NULL(prim);
  op_run_info->input_size = input_num;
  op_run_info->input_value.resize(input_num);
  for (size_t i = 0; i < input_num; i++) {
    auto in_arg = GetSrcPtr<ValuePtr>(res_mgr, inputs[i]);
    if (in_arg == nullptr) {
      MS_LOG(ERROR) << "Invalid input. Index: " << i;
      return RET_ERROR;
    }
    op_run_info->input_value[i] = in_arg;
  }
  return RET_OK;
}

STATUS DynamicOpInfer(size_t output_num, FrontendOpRunInfoPtr op_run_info, const DynamicOpInfo &extra_info) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  auto prim = op_run_info->op_prim;
  auto infer_operation = std::make_shared<mindspore::pynative::InferOperation>();
  MS_EXCEPTION_IF_NULL(infer_operation);
  py::scoped_interpreter py_scope;
  infer_operation->SetInputAbstract(op_run_info);
  AbstractBasePtr out_abs = nullptr;
  if (extra_info.output_shapes != nullptr && extra_info.output_dims != nullptr && extra_info.output_dtypes != nullptr) {
    auto shape = BuildShape(extra_info.output_shapes, extra_info.output_dims, output_num);
    auto type = BuildType(extra_info.output_dtypes, output_num);
    out_abs = BuildAbstract(shape, type);
  } else {
    MS_LOG(INFO) << "Output shapes and dtypes info is not specified completely, using inner infer.";
    prim->BeginRecordAddAttr();
    out_abs = OpInferShapeAndType(prim, op_run_info->input_abs);
    prim->EndRecordAddAttr();
  }
  MS_EXCEPTION_IF_NULL(out_abs);
  op_run_info->base_op_run_info.abstract = out_abs;
  return RET_OK;
}

void DynamicOpGetInputTensor(const FrontendOpRunInfoPtr &op_run_info, const std::string &device_target) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  mindspore::HashSet<size_t> input_to_attr = {};
  bool need_convert_input_to_attr = mindspore::pynative::PyNativeAlgo::DataConvert::NeedConvertConstInputToAttr(
    op_run_info, device_target, &input_to_attr);
  MS_LOG(DEBUG) << "Need convert input to addr " << need_convert_input_to_attr;
  (void)op_run_info->base_op_run_info.input_tensor.reserve(op_run_info->input_size);
  (void)op_run_info->base_op_run_info.input_mask.reserve(op_run_info->input_size);
  // Get input tensors.
  op_run_info->op_prim->BeginRecordAddAttr();
  for (size_t index = 0; index < op_run_info->input_size; ++index) {
    const ValuePtr &input_object = op_run_info->input_value[index];
    // convert const input to attr
    if (need_convert_input_to_attr && mindspore::pynative::PyNativeAlgo::DataConvert::RunOpConvertConstInputToAttr(
                                        op_run_info, input_object, index, input_to_attr)) {
      continue;
    }
    // Mark tensors, common tensor data : 0, weight param: 1, valuenode(float_, int_): 2
    mindspore::pynative::PyNativeAlgo::DataConvert::ConvertValueToTensor(op_run_info, input_object, index);
    // -1 indicates input_object is not a dynInput
    if (op_run_info->op_prim->HasAttr(mindspore::kAttrDynInputSizes) &&
        !input_object->isa<mindspore::ValueSequence>()) {
      auto dyn_v =
        mindspore::GetValue<const std::vector<int64_t>>(op_run_info->op_prim->GetAttr(mindspore::kAttrDynInputSizes));
      (void)dyn_v.emplace_back(-1);
      op_run_info->op_prim->set_attr(mindspore::kAttrDynInputSizes, mindspore::MakeValue(dyn_v));
    }
  }
  op_run_info->op_prim->EndRecordAddAttr();
  mindspore::pynative::PyNativeAlgo::DataConvert::ReplaceValueNodeWithParameter(op_run_info, device_target);
  mindspore::pynative::PyNativeAlgo::DataConvert::ReplaceReduceAxis(op_run_info);
}

MindRTBackendPtr DynamicOpGetMindRTBackend(ResMgrHandle res_mgr, const string &cur_device_target, uint32_t device_id) {
  auto res_mgr_ptr = reinterpret_cast<ResourceManager *>(res_mgr);
  auto cached_backend = res_mgr_ptr->GetBackendFromCache(cur_device_target);
  if (cached_backend != nullptr) {
    return cached_backend;
  } else {
    std::lock_guard<std::mutex> guard(mindspore::pipeline::Resource::GetBackendInitMutex());
    auto backend = std::make_shared<mindspore::compile::MindRTBackend>("ms", cur_device_target, device_id);
    MS_EXCEPTION_IF_NULL(backend);
    res_mgr_ptr->CacheBackend(cur_device_target, backend);
    return backend;
  }
}

ValuePtr DynamicOpRun(ResMgrHandle res_mgr, const FrontendOpRunInfoPtr &op_run_info) {
  MS_LOG(DEBUG) << "DynamicOpRun start";
  MS_EXCEPTION_IF_NULL(op_run_info);
  auto ms_context = mindspore::MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(mindspore::MS_CTX_DEVICE_ID);
  ms_context->set_param<bool>(mindspore::MS_CTX_ENABLE_PYNATIVE_INFER, true);
  auto cur_target = ms_context->get_param<std::string>(mindspore::MS_CTX_DEVICE_TARGET);
  op_run_info->base_op_run_info.device_target = cur_target;
  DynamicOpGetInputTensor(op_run_info, cur_target);
  // get graph info for checking it whether existing in the cache
  op_run_info->base_op_run_info.graph_info = mindspore::pynative::OpCompiler::GetInstance().GetSingleOpGraphInfo(
    op_run_info->base_op_run_info, op_run_info->op_prim);
  auto backend_op_run_info = std::make_shared<mindspore::BackendOpRunInfo>(
    op_run_info->base_op_run_info, std::make_shared<mindspore::Primitive>(*op_run_info->op_prim), true, false);

  mindspore::VectorRef outputs;
  const auto &cur_mindrt_backend = DynamicOpGetMindRTBackend(res_mgr, cur_target, device_id);
  MS_EXCEPTION_IF_NULL(cur_mindrt_backend);
  py::scoped_interpreter py_scope;
  if (op_run_info->base_op_run_info.use_dynamic_shape_process) {
    mindspore::AnfAlgo::SetDynamicAttrToPrim(backend_op_run_info->op_prim);
    cur_mindrt_backend->RunOpDynamic(backend_op_run_info, &outputs);
  } else {
    cur_mindrt_backend->RunOp(backend_op_run_info, &outputs);
  }

  if (op_run_info->base_op_run_info.has_dynamic_output) {
    op_run_info->base_op_run_info.abstract = backend_op_run_info->base_op_run_info.abstract;
  }
  const auto &result = mindspore::pynative::PyNativeAlgo::DataConvert::VectorRefToValue(outputs);
  ms_context->set_param<bool>(mindspore::MS_CTX_ENABLE_PYNATIVE_INFER, false);
  MS_LOG(DEBUG) << "DynamicOpRun end";
  return result;
}

STATUS MSDynamicGraphNewOp(ResMgrHandle res_mgr, const char *op_type, TensorHandle const inputs[], size_t input_num,
                           TensorHandle outputs[], size_t output_num, DynamicOpInfo extra_info) {
  MS_ERROR_IF_TRUE_W_RET_N_LOG(res_mgr == nullptr, RET_NULL_PTR, "Input Handle [res_mgr] is nullptr!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(inputs == nullptr, RET_NULL_PTR, "Input Handle [inputs] is nullptr!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(outputs == nullptr, RET_NULL_PTR, "Input Handle [outputs] is nullptr!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(input_num == 0, RET_NULL_PTR, "Input [input_num] must be non-zero!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(output_num == 0, RET_NULL_PTR, "Input [output_num] must be non-zero!");
  MS_ERROR_IF_TRUE_W_RET_N_LOG(CheckExtraInfo(extra_info) != RET_OK, RET_NULL_PTR, "Input [extra_info] is invalid!");
  try {
    auto res_mgr_ptr = reinterpret_cast<ResourceManager *>(res_mgr);
    FrontendOpRunInfoPtr op_run_info = nullptr;
    auto op_info = GenerateInnerInfo(res_mgr, op_type, inputs, input_num, output_num, extra_info);
    auto cached_run_info = res_mgr_ptr->GetOpRunInfoFromCache(op_info);
    if (cached_run_info != nullptr) {
      op_run_info = cached_run_info;
      // set inputs
      auto ret = OpRunInfoSetInputs(res_mgr, inputs, input_num, op_run_info);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Dynamic Op set inputs failed.";
        return RET_ERROR;
      }
    } else {
      // create op_run_info
      op_run_info = std::make_shared<mindspore::pynative::FrontendOpRunInfo>();
      op_run_info->base_op_run_info.op_name = op_type;
      op_run_info->grad_flag = false;
      // The input and output of some operators are always static shape
      static const std::unordered_set<std::string> static_shape_op_names = {
        mindspore::prim::kPrimNPUClearFloatStatusV2->name()};
      if (static_shape_op_names.count(op_run_info->base_op_run_info.op_name)) {
        op_run_info->base_op_run_info.use_dynamic_shape_process = false;
      }
      // create prim
      auto prim = std::make_shared<PrimitiveImpl>(op_type);
      op_run_info->op_prim = prim;
      // set inputs
      auto ret = OpRunInfoSetInputs(res_mgr, inputs, input_num, op_run_info);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Dynamic Op set inputs failed.";
        return RET_ERROR;
      }
      // set args
      if (extra_info.attr_names != nullptr && extra_info.attr_values != nullptr) {
        ret = OpSetAttrs(res_mgr, prim, extra_info.attr_names, extra_info.attr_values, extra_info.attr_num);
        if (ret != RET_OK) {
          MS_LOG(ERROR) << "Dynamic Op set attributes failed.";
          return RET_ERROR;
        }
      }
      // infer and set abstract
      ret = DynamicOpInfer(output_num, op_run_info, extra_info);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Dynamic Op infer shape and type failed.";
        return RET_ERROR;
      }
      // cache op run info
      res_mgr_ptr->CacheOpRunInfo(op_info, op_run_info);
    }

    // run op
    op_run_info->out_value = DynamicOpRun(res_mgr, op_run_info);
    if (op_run_info->out_value->isa<ValueSequenceImpl>()) {
      const auto &result_v_list = op_run_info->out_value->cast<ValueSequencePtr>();
      if (result_v_list->size() == 1 && op_run_info->base_op_run_info.abstract != nullptr &&
          !op_run_info->base_op_run_info.abstract->isa<mindspore::abstract::AbstractSequence>()) {
        op_run_info->out_value = result_v_list->value().front();
      }
    }

    // clear used input tensor
    op_run_info->base_op_run_info.input_tensor.clear();
    op_run_info->base_op_run_info.input_mask.clear();

    // get output tensor
    const std::vector<TensorPtr> &ref_outputs = ConvertOutputToTensor(op_run_info->out_value);
    if (ref_outputs.size() != output_num) {
      MS_LOG(ERROR) << "Invalid outputs number, it should be: " << ref_outputs.size() << ", but got: " << output_num;
      return RET_ERROR;
    }
    for (size_t i = 0; i < output_num; i++) {
      outputs[i] = GetRawPtr(res_mgr, ref_outputs[i]);
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Run op failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}
