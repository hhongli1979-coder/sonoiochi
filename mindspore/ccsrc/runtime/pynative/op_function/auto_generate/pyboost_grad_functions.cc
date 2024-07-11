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

#include "runtime/pynative/op_function/pyboost_grad_functions.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pynative/op_function/value_converter.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "runtime/pynative/op_function/pyboost_grad_functions.h"
#include "backend/graph_compiler/vmimpl.h"
#include "include/common/utils/python_adapter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "kernel/pyboost/auto_generate/abs.h"
#include "kernel/pyboost/auto_generate/adamw.h"
#include "kernel/pyboost/auto_generate/add_ext.h"
#include "kernel/pyboost/auto_generate/add_layernorm_v2.h"
#include "kernel/pyboost/auto_generate/add.h"
#include "kernel/pyboost/auto_generate/addmm.h"
#include "kernel/pyboost/auto_generate/arange.h"
#include "kernel/pyboost/auto_generate/argmax_ext.h"
#include "kernel/pyboost/auto_generate/argmax_with_value.h"
#include "kernel/pyboost/auto_generate/argmin_with_value.h"
#include "kernel/pyboost/auto_generate/atan2_ext.h"
#include "kernel/pyboost/auto_generate/avg_pool2d_grad.h"
#include "kernel/pyboost/auto_generate/avg_pool2d.h"
#include "kernel/pyboost/auto_generate/batch_mat_mul.h"
#include "kernel/pyboost/auto_generate/batch_norm_ext.h"
#include "kernel/pyboost/auto_generate/batch_norm_grad_ext.h"
#include "kernel/pyboost/auto_generate/binary_cross_entropy_grad.h"
#include "kernel/pyboost/auto_generate/binary_cross_entropy.h"
#include "kernel/pyboost/auto_generate/binary_cross_entropy_with_logits_backward.h"
#include "kernel/pyboost/auto_generate/binary_cross_entropy_with_logits.h"
#include "kernel/pyboost/auto_generate/bmm_ext.h"
#include "kernel/pyboost/auto_generate/broadcast_to.h"
#include "kernel/pyboost/auto_generate/cast.h"
#include "kernel/pyboost/auto_generate/ceil.h"
#include "kernel/pyboost/auto_generate/chunk.h"
#include "kernel/pyboost/auto_generate/clamp_scalar.h"
#include "kernel/pyboost/auto_generate/clamp_tensor.h"
#include "kernel/pyboost/auto_generate/col2im_ext.h"
#include "kernel/pyboost/auto_generate/col2im_grad.h"
#include "kernel/pyboost/auto_generate/concat.h"
#include "kernel/pyboost/auto_generate/constant_pad_nd.h"
#include "kernel/pyboost/auto_generate/contiguous.h"
#include "kernel/pyboost/auto_generate/convolution_grad.h"
#include "kernel/pyboost/auto_generate/convolution.h"
#include "kernel/pyboost/auto_generate/copy.h"
#include "kernel/pyboost/auto_generate/cos.h"
#include "kernel/pyboost/auto_generate/cumsum_ext.h"
#include "kernel/pyboost/auto_generate/dense.h"
#include "kernel/pyboost/auto_generate/div.h"
#include "kernel/pyboost/auto_generate/divmod.h"
#include "kernel/pyboost/auto_generate/dot.h"
#include "kernel/pyboost/auto_generate/dropout_do_mask_ext.h"
#include "kernel/pyboost/auto_generate/dropout_ext.h"
#include "kernel/pyboost/auto_generate/dropout_gen_mask_ext.h"
#include "kernel/pyboost/auto_generate/dropout_grad_ext.h"
#include "kernel/pyboost/auto_generate/elu_ext.h"
#include "kernel/pyboost/auto_generate/elu_grad_ext.h"
#include "kernel/pyboost/auto_generate/embedding_dense_backward.h"
#include "kernel/pyboost/auto_generate/embedding.h"
#include "kernel/pyboost/auto_generate/equal.h"
#include "kernel/pyboost/auto_generate/erf.h"
#include "kernel/pyboost/auto_generate/erfinv.h"
#include "kernel/pyboost/auto_generate/exp.h"
#include "kernel/pyboost/auto_generate/eye.h"
#include "kernel/pyboost/auto_generate/ffn_ext.h"
#include "kernel/pyboost/auto_generate/fill_scalar.h"
#include "kernel/pyboost/auto_generate/fill_tensor.h"
#include "kernel/pyboost/auto_generate/flash_attention_score_grad.h"
#include "kernel/pyboost/auto_generate/flash_attention_score.h"
#include "kernel/pyboost/auto_generate/flatten_ext.h"
#include "kernel/pyboost/auto_generate/floor.h"
#include "kernel/pyboost/auto_generate/gather_d_grad_v2.h"
#include "kernel/pyboost/auto_generate/gather_d.h"
#include "kernel/pyboost/auto_generate/gelu_grad.h"
#include "kernel/pyboost/auto_generate/gelu.h"
#include "kernel/pyboost/auto_generate/generator.h"
#include "kernel/pyboost/auto_generate/greater_equal.h"
#include "kernel/pyboost/auto_generate/greater.h"
#include "kernel/pyboost/auto_generate/grid_sampler_2d_grad.h"
#include "kernel/pyboost/auto_generate/grid_sampler_2d.h"
#include "kernel/pyboost/auto_generate/grid_sampler_3d_grad.h"
#include "kernel/pyboost/auto_generate/grid_sampler_3d.h"
#include "kernel/pyboost/auto_generate/group_norm_grad.h"
#include "kernel/pyboost/auto_generate/group_norm.h"
#include "kernel/pyboost/auto_generate/im2col_ext.h"
#include "kernel/pyboost/auto_generate/index_add_ext.h"
#include "kernel/pyboost/auto_generate/index_select.h"
#include "kernel/pyboost/auto_generate/isclose.h"
#include "kernel/pyboost/auto_generate/isfinite.h"
#include "kernel/pyboost/auto_generate/layer_norm_ext.h"
#include "kernel/pyboost/auto_generate/layer_norm_grad_ext.h"
#include "kernel/pyboost/auto_generate/leaky_relu_ext.h"
#include "kernel/pyboost/auto_generate/leaky_relu_grad_ext.h"
#include "kernel/pyboost/auto_generate/less_equal.h"
#include "kernel/pyboost/auto_generate/less.h"
#include "kernel/pyboost/auto_generate/lin_space_ext.h"
#include "kernel/pyboost/auto_generate/log.h"
#include "kernel/pyboost/auto_generate/logical_and.h"
#include "kernel/pyboost/auto_generate/logical_not.h"
#include "kernel/pyboost/auto_generate/logical_or.h"
#include "kernel/pyboost/auto_generate/masked_fill.h"
#include "kernel/pyboost/auto_generate/matmul_ext.h"
#include "kernel/pyboost/auto_generate/matmul.h"
#include "kernel/pyboost/auto_generate/matrix_inverse_ext.h"
#include "kernel/pyboost/auto_generate/max.h"
#include "kernel/pyboost/auto_generate/max_pool_grad_with_indices.h"
#include "kernel/pyboost/auto_generate/max_pool_grad_with_mask.h"
#include "kernel/pyboost/auto_generate/max_pool_with_indices.h"
#include "kernel/pyboost/auto_generate/max_pool_with_mask.h"
#include "kernel/pyboost/auto_generate/maximum.h"
#include "kernel/pyboost/auto_generate/mean_ext.h"
#include "kernel/pyboost/auto_generate/min.h"
#include "kernel/pyboost/auto_generate/minimum.h"
#include "kernel/pyboost/auto_generate/mul.h"
#include "kernel/pyboost/auto_generate/mv.h"
#include "kernel/pyboost/auto_generate/neg.h"
#include "kernel/pyboost/auto_generate/non_zero_ext.h"
#include "kernel/pyboost/auto_generate/non_zero.h"
#include "kernel/pyboost/auto_generate/norm.h"
#include "kernel/pyboost/auto_generate/normal_float_float.h"
#include "kernel/pyboost/auto_generate/normal_float_tensor.h"
#include "kernel/pyboost/auto_generate/normal_tensor_float.h"
#include "kernel/pyboost/auto_generate/normal_tensor_tensor.h"
#include "kernel/pyboost/auto_generate/not_equal.h"
#include "kernel/pyboost/auto_generate/one_hot_ext.h"
#include "kernel/pyboost/auto_generate/ones_like_ext.h"
#include "kernel/pyboost/auto_generate/ones.h"
#include "kernel/pyboost/auto_generate/pow.h"
#include "kernel/pyboost/auto_generate/prod_ext.h"
#include "kernel/pyboost/auto_generate/rand_ext.h"
#include "kernel/pyboost/auto_generate/rand_like_ext.h"
#include "kernel/pyboost/auto_generate/reciprocal.h"
#include "kernel/pyboost/auto_generate/reduce_all.h"
#include "kernel/pyboost/auto_generate/reduce_any.h"
#include "kernel/pyboost/auto_generate/reflection_pad_1d_grad.h"
#include "kernel/pyboost/auto_generate/reflection_pad_1d.h"
#include "kernel/pyboost/auto_generate/reflection_pad_2d_grad.h"
#include "kernel/pyboost/auto_generate/reflection_pad_2d.h"
#include "kernel/pyboost/auto_generate/reflection_pad_3d_grad.h"
#include "kernel/pyboost/auto_generate/reflection_pad_3d.h"
#include "kernel/pyboost/auto_generate/relu_grad.h"
#include "kernel/pyboost/auto_generate/relu.h"
#include "kernel/pyboost/auto_generate/repeat_interleave_grad.h"
#include "kernel/pyboost/auto_generate/repeat_interleave_int.h"
#include "kernel/pyboost/auto_generate/repeat_interleave_tensor.h"
#include "kernel/pyboost/auto_generate/replication_pad_1d_grad.h"
#include "kernel/pyboost/auto_generate/replication_pad_1d.h"
#include "kernel/pyboost/auto_generate/replication_pad_2d_grad.h"
#include "kernel/pyboost/auto_generate/replication_pad_2d.h"
#include "kernel/pyboost/auto_generate/replication_pad_3d_grad.h"
#include "kernel/pyboost/auto_generate/replication_pad_3d.h"
#include "kernel/pyboost/auto_generate/reshape.h"
#include "kernel/pyboost/auto_generate/reverse_v2.h"
#include "kernel/pyboost/auto_generate/rms_norm_grad.h"
#include "kernel/pyboost/auto_generate/rms_norm.h"
#include "kernel/pyboost/auto_generate/rsqrt.h"
#include "kernel/pyboost/auto_generate/scatter_add_ext.h"
#include "kernel/pyboost/auto_generate/scatter.h"
#include "kernel/pyboost/auto_generate/searchsorted.h"
#include "kernel/pyboost/auto_generate/select.h"
#include "kernel/pyboost/auto_generate/sigmoid_grad.h"
#include "kernel/pyboost/auto_generate/sigmoid.h"
#include "kernel/pyboost/auto_generate/sign.h"
#include "kernel/pyboost/auto_generate/silu_grad.h"
#include "kernel/pyboost/auto_generate/silu.h"
#include "kernel/pyboost/auto_generate/sin.h"
#include "kernel/pyboost/auto_generate/slice_ext.h"
#include "kernel/pyboost/auto_generate/softmax_backward.h"
#include "kernel/pyboost/auto_generate/softmax.h"
#include "kernel/pyboost/auto_generate/softplus_ext.h"
#include "kernel/pyboost/auto_generate/softplus_grad_ext.h"
#include "kernel/pyboost/auto_generate/sort_ext.h"
#include "kernel/pyboost/auto_generate/split_tensor.h"
#include "kernel/pyboost/auto_generate/split_with_size.h"
#include "kernel/pyboost/auto_generate/sqrt.h"
#include "kernel/pyboost/auto_generate/square.h"
#include "kernel/pyboost/auto_generate/stack_ext.h"
#include "kernel/pyboost/auto_generate/sub_ext.h"
#include "kernel/pyboost/auto_generate/sub.h"
#include "kernel/pyboost/auto_generate/sum_ext.h"
#include "kernel/pyboost/auto_generate/tanh_grad.h"
#include "kernel/pyboost/auto_generate/tanh.h"
#include "kernel/pyboost/auto_generate/tile.h"
#include "kernel/pyboost/auto_generate/topk_ext.h"
#include "kernel/pyboost/auto_generate/transpose.h"
#include "kernel/pyboost/auto_generate/triu.h"
#include "kernel/pyboost/auto_generate/uniform_ext.h"
#include "kernel/pyboost/auto_generate/unique2.h"
#include "kernel/pyboost/auto_generate/unique_dim.h"
#include "kernel/pyboost/auto_generate/upsample_bilinear2d_grad.h"
#include "kernel/pyboost/auto_generate/upsample_bilinear2d.h"
#include "kernel/pyboost/auto_generate/upsample_linear1d_grad.h"
#include "kernel/pyboost/auto_generate/upsample_linear1d.h"
#include "kernel/pyboost/auto_generate/upsample_nearest1d_grad.h"
#include "kernel/pyboost/auto_generate/upsample_nearest1d.h"
#include "kernel/pyboost/auto_generate/upsample_nearest2d_grad.h"
#include "kernel/pyboost/auto_generate/upsample_nearest2d.h"
#include "kernel/pyboost/auto_generate/upsample_nearest3d_grad.h"
#include "kernel/pyboost/auto_generate/upsample_nearest3d.h"
#include "kernel/pyboost/auto_generate/upsample_trilinear3d_grad.h"
#include "kernel/pyboost/auto_generate/upsample_trilinear3d.h"
#include "kernel/pyboost/auto_generate/zeros_like_ext.h"
#include "kernel/pyboost/auto_generate/zeros.h"
#include "kernel/pyboost/auto_generate/dynamic_quant_ext.h"
#include "kernel/pyboost/auto_generate/grouped_matmul.h"
#include "kernel/pyboost/auto_generate/moe_finalize_routing.h"
#include "kernel/pyboost/auto_generate/quant_batch_matmul.h"
#include "kernel/pyboost/auto_generate/quant_v2.h"
#include "kernel/pyboost/auto_generate/weight_quant_batch_matmul.h"

namespace mindspore::runtime {
namespace {
session::BackendOpRunInfoPtr GetBackendOpRunInfo(OpRunnerInfo *op_runner_info) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  MS_EXCEPTION_IF_NULL(op_runner_info->prim);
  pynative::BaseOpRunInfo base_op_run_info;
  base_op_run_info.op_name = op_runner_info->prim->name();
  base_op_run_info.device_target = op_runner_info->device_target;
  base_op_run_info.expanded_input_values = op_runner_info->inputs;
  base_op_run_info.input_types = op_runner_info->inputs_mask;
  // Do infer and refresh output abstract
  op_runner_info->output_abs = kernel::pyboost::PyBoostUtils::InferByOpDef(op_runner_info->prim, op_runner_info->inputs_abs);
  base_op_run_info.abstract = op_runner_info->output_abs ;
  return std::make_shared<BackendOpRunInfo>(base_op_run_info, op_runner_info->prim, false, false);
}
}

PyBoostOpExecute& PyBoostOpExecute::GetInstance() {
  static PyBoostOpExecute instance;
  return instance;
}

bool PyBoostOpExecute::IsPyBoostOpRegistered(const std::string &op_name) {
  return grad_op_func_map_.find(op_name) != grad_op_func_map_.end();
}

void PyBoostOpExecute::Execute(OpRunnerInfo *op_runner_info, VectorRef *op_outputs) {
 #ifndef ENABLE_TEST
  GilReleaseWithCheck release_gil;
  MS_EXCEPTION_IF_NULL(op_runner_info);
  const auto it = grad_op_func_map_.find(op_runner_info->prim->name());
  // Run op by pyboost
  if (it != grad_op_func_map_.end() && 
      (kernel::pyboost::PyBoostUtils::IsKernelModRegistered(op_runner_info->device_target, op_runner_info->prim->name())
       || kernel::pyboost::PyBoostUtils::IsPyBoostCustomRegistered(op_runner_info->device_target, op_runner_info->prim->name()))) {
    const auto &func = FuncCast<Func>(it->second);
    MS_EXCEPTION_IF_NULL(func);
    func(op_runner_info, op_outputs);
    return;
  }
  // Run op by single op graph
  RunOpDeprecated(op_runner_info, op_outputs);
#else
  RunOpInVm(op_runner_info, op_outputs);
#endif
}

void PyBoostOpExecute::RunPyBoostCall(OpRunnerInfo *op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  const auto &func = FuncCast<Func>(grad_op_func_map_.at(op_runner_info->prim->name()));
  MS_EXCEPTION_IF_NULL(func);
  func(op_runner_info, op_outputs);
}

void PyBoostOpExecute::RunOpDeprecated(OpRunnerInfo *op_runner_info, VectorRef *op_outputs) {
  // For call runop
  const auto &backend_op_run_info = GetBackendOpRunInfo(op_runner_info);
  // Do infer and refresh output abstract
  op_runner_info->output_abs = kernel::pyboost::PyBoostUtils::InferByOpDef(op_runner_info->prim, op_runner_info->inputs_abs);
  backend_op_run_info->base_op_run_info.abstract = op_runner_info->output_abs ;
  // Call single op graph run
  GetMindRtBackend(op_runner_info->device_target);
  backend_op_run_info->base_op_run_info.use_dynamic_shape_process = true;
  backend_op_run_info->op_prim = std::make_shared<Primitive>(*op_runner_info->prim);
  AnfAlgo::SetDynamicAttrToPrim(backend_op_run_info->op_prim);
  backend_->RunOpDynamic(backend_op_run_info, op_outputs);
}

void PyBoostOpExecute::RunOpInVm(OpRunnerInfo *op_runner_info, VectorRef *op_outputs) {
  VectorRef args;
  std::transform(op_runner_info->inputs.begin(), op_runner_info->inputs.end(), std::back_inserter(args),
                 [](const auto &value) { return value; });
  py::gil_scoped_acquire gil;
  auto result = compile::RunOperation(op_runner_info->prim, args);
  if (utils::isa<PyObjectRef>(result)) {
    PyObjectRef py_ref = utils::cast<PyObjectRef>(result);
    py::object value = py_ref.object_;
    auto result_v = python_adapter::PyAdapterCallback::PyDataToValue(value);
    if (!result_v->isa<ValueSequence>()) {
      (void)op_outputs->emplace_back(result_v);
    } else {
      auto seq = result_v->cast<ValueSequencePtr>();
          std::transform(seq->value().begin(), seq->value().end(), std::back_inserter(*op_outputs),
                         [](const auto &value) { return value; });
    }
    op_runner_info->output_abs = result_v->ToAbstract()->Broaden();
    return;
  }

  MS_LOG(EXCEPTION) << "prim: " << op_runner_info->prim->name() << "did not has vm op!";
}

void PyBoostOpExecute::GetMindRtBackend(const string &cur_device_target) {
  if (backend_ != nullptr) {
    return;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto backend = std::make_shared<compile::MindRTBackend>("ms", cur_device_target, device_id);
  backend_ = backend;
}

void Pyboost_Abs(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Abs, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_AdamW(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(AdamW, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto var = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto m = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto v = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto max_v = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto gradient = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  auto step = ValueConverter::ToTensor(op_runner_info->inputs, kIndex5);
  auto lr = ValueConverter::ToFloat(op_runner_info->inputs, kIndex6);
  auto beta1 = ValueConverter::ToFloat(op_runner_info->inputs, kIndex7);
  auto beta2 = ValueConverter::ToFloat(op_runner_info->inputs, kIndex8);
  auto decay = ValueConverter::ToFloat(op_runner_info->inputs, kIndex9);
  auto eps = ValueConverter::ToFloat(op_runner_info->inputs, kIndex10);
  auto amsgrad = ValueConverter::ToBool(op_runner_info->inputs, kIndex11);
  auto maximize = ValueConverter::ToBool(op_runner_info->inputs, kIndex12);
  var = ValueConverter::ContiguousTensorValue(op_runner_info, var);
  m = ValueConverter::ContiguousTensorValue(op_runner_info, m);
  v = ValueConverter::ContiguousTensorValue(op_runner_info, v);
  max_v = ValueConverter::ContiguousTensorValue(op_runner_info, max_v);
  gradient = ValueConverter::ContiguousTensorValue(op_runner_info, gradient);
  step = ValueConverter::ContiguousTensorValue(op_runner_info, step);
  (void)op->Call(var, m, v, max_v, gradient, step, lr, beta1, beta2, decay, eps, amsgrad, maximize);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_AddExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(AddExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto alpha = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other, alpha);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_AddLayerNormV2(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(AddLayerNormV2, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x1 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto gamma = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto beta = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto epsilon = ValueConverter::ToFloat(op_runner_info->inputs, kIndex4);
  auto additionalOut = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  x1 = ValueConverter::ContiguousTensorValue(op_runner_info, x1);
  x2 = ValueConverter::ContiguousTensorValue(op_runner_info, x2);
  gamma = ValueConverter::ContiguousTensorValue(op_runner_info, gamma);
  beta = ValueConverter::ContiguousTensorValue(op_runner_info, beta);
  (void)op->Call(x1, x2, gamma, beta, epsilon, additionalOut);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Add(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Add, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Addmm(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Addmm, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mat1 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto mat2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto beta = ValueConverter::ToScalar(op_runner_info->inputs, kIndex3);
  auto alpha = ValueConverter::ToScalar(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  mat1 = ValueConverter::ContiguousTensorValue(op_runner_info, mat1);
  mat2 = ValueConverter::ContiguousTensorValue(op_runner_info, mat2);
  (void)op->Call(input, mat1, mat2, beta, alpha);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Arange(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Arange, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto start = ValueConverter::ToScalar(op_runner_info->inputs, kIndex0);
  auto end = ValueConverter::ToScalar(op_runner_info->inputs, kIndex1);
  auto step = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  (void)op->Call(start, end, step, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ArgMaxExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ArgMaxExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex1);
  auto keepdim = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dim, keepdim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ArgMaxWithValue(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ArgMaxWithValue, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto keep_dims = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis, keep_dims);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ArgMinWithValue(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ArgMinWithValue, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto keep_dims = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis, keep_dims);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Atan2Ext(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Atan2Ext, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_AvgPool2DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(AvgPool2DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto image = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  auto ceil_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  auto count_include_pad = ValueConverter::ToBool(op_runner_info->inputs, kIndex6);
  auto divisor_override = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex7);
  grad = ValueConverter::ContiguousTensorValue(op_runner_info, grad);
  image = ValueConverter::ContiguousTensorValue(op_runner_info, image);
  (void)op->Call(grad, image, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_AvgPool2D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(AvgPool2D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto ceil_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  auto count_include_pad = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  auto divisor_override = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex6);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BatchMatMul(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BatchMatMul, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto transpose_a = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto transpose_b = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  (void)op->Call(x, y, transpose_a, transpose_b);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BatchNormExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BatchNormExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto bias = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto running_mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto runnning_var = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  auto training = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  auto momentum = ValueConverter::ToFloat(op_runner_info->inputs, kIndex6);
  auto epsilon = ValueConverter::ToFloat(op_runner_info->inputs, kIndex7);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  running_mean = ValueConverter::ContiguousTensorValue(op_runner_info, running_mean);
  runnning_var = ValueConverter::ContiguousTensorValue(op_runner_info, runnning_var);
  (void)op->Call(input, weight, bias, running_mean, runnning_var, training, momentum, epsilon);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BatchNormGradExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BatchNormGradExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto running_mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto running_var = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  auto saved_mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex5);
  auto saved_rstd = ValueConverter::ToTensor(op_runner_info->inputs, kIndex6);
  auto training = ValueConverter::ToBool(op_runner_info->inputs, kIndex7);
  auto eps = ValueConverter::ToFloat(op_runner_info->inputs, kIndex8);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  running_mean = ValueConverter::ContiguousTensorValue(op_runner_info, running_mean);
  running_var = ValueConverter::ContiguousTensorValue(op_runner_info, running_var);
  saved_mean = ValueConverter::ContiguousTensorValue(op_runner_info, saved_mean);
  saved_rstd = ValueConverter::ContiguousTensorValue(op_runner_info, saved_rstd);
  (void)op->Call(dout, input, weight, running_mean, running_var, saved_mean, saved_rstd, training, eps);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BinaryCrossEntropyGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BinaryCrossEntropyGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto target = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto weight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto reduction = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  target = ValueConverter::ContiguousTensorValue(op_runner_info, target);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  (void)op->Call(input, target, grad_output, weight, reduction);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BinaryCrossEntropy(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BinaryCrossEntropy, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto target = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto weight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto reduction = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  target = ValueConverter::ContiguousTensorValue(op_runner_info, target);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  (void)op->Call(input, target, weight, reduction);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BinaryCrossEntropyWithLogitsBackward(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BinaryCrossEntropyWithLogitsBackward, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto target = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto weight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto posWeight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto reduction = ValueConverter::ToInt(op_runner_info->inputs, kIndex5);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  target = ValueConverter::ContiguousTensorValue(op_runner_info, target);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  posWeight = ValueConverter::ContiguousTensorValue(op_runner_info, posWeight);
  (void)op->Call(grad_output, input, target, weight, posWeight, reduction);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BCEWithLogitsLoss(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BCEWithLogitsLoss, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto logits = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto label = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto weight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto posWeight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto reduction = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  logits = ValueConverter::ContiguousTensorValue(op_runner_info, logits);
  label = ValueConverter::ContiguousTensorValue(op_runner_info, label);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  posWeight = ValueConverter::ContiguousTensorValue(op_runner_info, posWeight);
  (void)op->Call(logits, label, weight, posWeight, reduction);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BatchMatMulExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BatchMatMulExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mat2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  mat2 = ValueConverter::ContiguousTensorValue(op_runner_info, mat2);
  (void)op->Call(input, mat2);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_BroadcastTo(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(BroadcastTo, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  (void)op->Call(input, shape);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Cast(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Cast, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dtype = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  (void)op->Call(input_x, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Ceil(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Ceil, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Chunk(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Chunk, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto chunks = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, chunks, dim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ClampScalar(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ClampScalar, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto min = ValueConverter::ToScalarOptional(op_runner_info->inputs, kIndex1);
  auto max = ValueConverter::ToScalarOptional(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, min, max);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ClampTensor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ClampTensor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto min = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex1);
  auto max = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  min = ValueConverter::ContiguousTensorValue(op_runner_info, min);
  max = ValueConverter::ContiguousTensorValue(op_runner_info, max);
  (void)op->Call(input, min, max);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Col2ImExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Col2ImExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex5);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, output_size, kernel_size, dilation, padding, stride);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Col2ImGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Col2ImGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, kernel_size, dilation, padding, stride);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Concat(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Concat, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto tensors = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  tensors = ValueConverter::ContiguousTensorValue(op_runner_info, tensors);
  (void)op->Call(tensors, axis);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ConstantPadND(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ConstantPadND, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto value = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding, value);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Contiguous(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Contiguous, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ConvolutionGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ConvolutionGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex5);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex6);
  auto transposed = ValueConverter::ToBool(op_runner_info->inputs, kIndex7);
  auto output_padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex8);
  auto groups = ValueConverter::ToInt(op_runner_info->inputs, kIndex9);
  auto output_mask = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex10);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(dout, input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, output_mask);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Convolution(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Convolution, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex5);
  auto transposed = ValueConverter::ToBool(op_runner_info->inputs, kIndex6);
  auto output_padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex7);
  auto groups = ValueConverter::ToInt(op_runner_info->inputs, kIndex8);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Copy(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Copy, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Cos(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Cos, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_CumsumExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(CumsumExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dim, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Dense(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Dense, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(input, weight, bias);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Div(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Div, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  (void)op->Call(x, y);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_DivMod(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(DivMod, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto rounding_mode = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  (void)op->Call(x, y, rounding_mode);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Dot(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Dot, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_DropoutDoMaskExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(DropoutDoMaskExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mask = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto p = ValueConverter::ToFloat(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  mask = ValueConverter::ContiguousTensorValue(op_runner_info, mask);
  (void)op->Call(input, mask, p);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_DropoutExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(DropoutExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto p = ValueConverter::ToFloat(op_runner_info->inputs, kIndex1);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(input, p, seed, offset);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_DropoutGenMaskExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(DropoutGenMaskExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto p = ValueConverter::ToFloat(op_runner_info->inputs, kIndex1);
  auto seed = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto offset = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto dtype = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  (void)op->Call(shape, p, seed, offset, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_DropoutGradExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(DropoutGradExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mask = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto p = ValueConverter::ToFloat(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  mask = ValueConverter::ContiguousTensorValue(op_runner_info, mask);
  (void)op->Call(input, mask, p);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_EluExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(EluExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto alpha = ValueConverter::ToFloat(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, alpha);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_EluGradExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(EluGradExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto alpha = ValueConverter::ToFloat(op_runner_info->inputs, kIndex2);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(dout, x, alpha);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_EmbeddingDenseBackward(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(EmbeddingDenseBackward, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto indices = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto num_weights = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto padding_idx = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  auto scale_grad_by_freq = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  grad = ValueConverter::ContiguousTensorValue(op_runner_info, grad);
  indices = ValueConverter::ContiguousTensorValue(op_runner_info, indices);
  (void)op->Call(grad, indices, num_weights, padding_idx, scale_grad_by_freq);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Embedding(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Embedding, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding_idx = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  auto max_norm = ValueConverter::ToFloatOptional(op_runner_info->inputs, kIndex3);
  auto norm_type = ValueConverter::ToFloat(op_runner_info->inputs, kIndex4);
  auto scale_grad_by_freq = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  (void)op->Call(input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Equal(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Equal, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Erf(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Erf, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Erfinv(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Erfinv, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Exp(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Exp, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Eye(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Eye, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto n = ValueConverter::ToInt(op_runner_info->inputs, kIndex0);
  auto m = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto dtype = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  (void)op->Call(n, m, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_FFNExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(FFNExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto weight1 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto weight2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto expertTokens = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  auto bias1 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto bias2 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex5);
  auto scale = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex6);
  auto offset = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex7);
  auto deqScale1 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex8);
  auto deqScale2 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex9);
  auto antiquant_scale1 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex10);
  auto antiquant_scale2 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex11);
  auto antiquant_offset1 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex12);
  auto antiquant_offset2 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex13);
  auto activation = ValueConverter::ToInt(op_runner_info->inputs, kIndex14);
  auto inner_precise = ValueConverter::ToInt(op_runner_info->inputs, kIndex15);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  weight1 = ValueConverter::ContiguousTensorValue(op_runner_info, weight1);
  weight2 = ValueConverter::ContiguousTensorValue(op_runner_info, weight2);
  bias1 = ValueConverter::ContiguousTensorValue(op_runner_info, bias1);
  bias2 = ValueConverter::ContiguousTensorValue(op_runner_info, bias2);
  scale = ValueConverter::ContiguousTensorValue(op_runner_info, scale);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  deqScale1 = ValueConverter::ContiguousTensorValue(op_runner_info, deqScale1);
  deqScale2 = ValueConverter::ContiguousTensorValue(op_runner_info, deqScale2);
  antiquant_scale1 = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_scale1);
  antiquant_scale2 = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_scale2);
  antiquant_offset1 = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_offset1);
  antiquant_offset2 = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_offset2);
  (void)op->Call(x, weight1, weight2, expertTokens, bias1, bias2, scale, offset, deqScale1, deqScale2, antiquant_scale1, antiquant_scale2, antiquant_offset1, antiquant_offset2, activation, inner_precise);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_FillScalar(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(FillScalar, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto fill_value = ValueConverter::ToScalar(op_runner_info->inputs, kIndex1);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  (void)op->Call(size, fill_value, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_FillTensor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(FillTensor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto fill_value = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  fill_value = ValueConverter::ContiguousTensorValue(op_runner_info, fill_value);
  (void)op->Call(size, fill_value, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_FlashAttentionScoreGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(FlashAttentionScoreGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto query = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto key = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto value = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto pse_shift = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto drop_mask = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex5);
  auto padding_mask = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex6);
  auto atten_mask = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex7);
  auto softmax_max = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex8);
  auto softmax_sum = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex9);
  auto softmax_in = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex10);
  auto attention_in = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex11);
  auto prefix = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex12);
  auto actual_seq_qlen = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex13);
  auto actual_seq_kvlen = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex14);
  auto head_num = ValueConverter::ToInt(op_runner_info->inputs, kIndex15);
  auto keep_prob = ValueConverter::ToFloat(op_runner_info->inputs, kIndex16);
  auto scale_value = ValueConverter::ToFloat(op_runner_info->inputs, kIndex17);
  auto pre_tokens = ValueConverter::ToInt(op_runner_info->inputs, kIndex18);
  auto next_tokens = ValueConverter::ToInt(op_runner_info->inputs, kIndex19);
  auto inner_precise = ValueConverter::ToInt(op_runner_info->inputs, kIndex20);
  auto input_layout = ValueConverter::ToInt(op_runner_info->inputs, kIndex21);
  auto sparse_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex22);
  query = ValueConverter::ContiguousTensorValue(op_runner_info, query);
  key = ValueConverter::ContiguousTensorValue(op_runner_info, key);
  value = ValueConverter::ContiguousTensorValue(op_runner_info, value);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  pse_shift = ValueConverter::ContiguousTensorValue(op_runner_info, pse_shift);
  drop_mask = ValueConverter::ContiguousTensorValue(op_runner_info, drop_mask);
  padding_mask = ValueConverter::ContiguousTensorValue(op_runner_info, padding_mask);
  atten_mask = ValueConverter::ContiguousTensorValue(op_runner_info, atten_mask);
  softmax_max = ValueConverter::ContiguousTensorValue(op_runner_info, softmax_max);
  softmax_sum = ValueConverter::ContiguousTensorValue(op_runner_info, softmax_sum);
  softmax_in = ValueConverter::ContiguousTensorValue(op_runner_info, softmax_in);
  attention_in = ValueConverter::ContiguousTensorValue(op_runner_info, attention_in);
  (void)op->Call(query, key, value, dy, pse_shift, drop_mask, padding_mask, atten_mask, softmax_max, softmax_sum, softmax_in, attention_in, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_FlashAttentionScore(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(FlashAttentionScore, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto query = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto key = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto value = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto real_shift = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto drop_mask = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto padding_mask = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex5);
  auto attn_mask = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex6);
  auto prefix = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex7);
  auto actual_seq_qlen = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex8);
  auto actual_seq_kvlen = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex9);
  auto head_num = ValueConverter::ToInt(op_runner_info->inputs, kIndex10);
  auto keep_prob = ValueConverter::ToFloat(op_runner_info->inputs, kIndex11);
  auto scale_value = ValueConverter::ToFloat(op_runner_info->inputs, kIndex12);
  auto pre_tokens = ValueConverter::ToInt(op_runner_info->inputs, kIndex13);
  auto next_tokens = ValueConverter::ToInt(op_runner_info->inputs, kIndex14);
  auto inner_precise = ValueConverter::ToInt(op_runner_info->inputs, kIndex15);
  auto input_layout = ValueConverter::ToInt(op_runner_info->inputs, kIndex16);
  auto sparse_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex17);
  query = ValueConverter::ContiguousTensorValue(op_runner_info, query);
  key = ValueConverter::ContiguousTensorValue(op_runner_info, key);
  value = ValueConverter::ContiguousTensorValue(op_runner_info, value);
  real_shift = ValueConverter::ContiguousTensorValue(op_runner_info, real_shift);
  drop_mask = ValueConverter::ContiguousTensorValue(op_runner_info, drop_mask);
  padding_mask = ValueConverter::ContiguousTensorValue(op_runner_info, padding_mask);
  attn_mask = ValueConverter::ContiguousTensorValue(op_runner_info, attn_mask);
  (void)op->Call(query, key, value, real_shift, drop_mask, padding_mask, attn_mask, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_FlattenExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(FlattenExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto start_dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto end_dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, start_dim, end_dim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Floor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Floor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GatherDGradV2(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GatherDGradV2, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto index = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  index = ValueConverter::ContiguousTensorValue(op_runner_info, index);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  (void)op->Call(x, dim, index, dout);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GatherD(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GatherD, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto index = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  index = ValueConverter::ContiguousTensorValue(op_runner_info, index);
  (void)op->Call(x, dim, index);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GeLUGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GeLUGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  (void)op->Call(dy, x, y);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GeLU(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GeLU, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Generator(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Generator, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto cmd = ValueConverter::ToInt(op_runner_info->inputs, kIndex0);
  auto inputs = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  inputs = ValueConverter::ContiguousTensorValue(op_runner_info, inputs);
  (void)op->Call(cmd, inputs);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GreaterEqual(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GreaterEqual, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Greater(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Greater, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GridSampler2DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GridSampler2DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto grid = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto interpolation_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto padding_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  grad = ValueConverter::ContiguousTensorValue(op_runner_info, grad);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  grid = ValueConverter::ContiguousTensorValue(op_runner_info, grid);
  (void)op->Call(grad, input_x, grid, interpolation_mode, padding_mode, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GridSampler2D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GridSampler2D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto grid = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto interpolation_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto padding_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  grid = ValueConverter::ContiguousTensorValue(op_runner_info, grid);
  (void)op->Call(input_x, grid, interpolation_mode, padding_mode, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GridSampler3DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GridSampler3DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto grid = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto interpolation_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto padding_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  grad = ValueConverter::ContiguousTensorValue(op_runner_info, grad);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  grid = ValueConverter::ContiguousTensorValue(op_runner_info, grid);
  (void)op->Call(grad, input_x, grid, interpolation_mode, padding_mode, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GridSampler3D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GridSampler3D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto grid = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto interpolation_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto padding_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  grid = ValueConverter::ContiguousTensorValue(op_runner_info, grid);
  (void)op->Call(input_x, grid, interpolation_mode, padding_mode, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GroupNormGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GroupNormGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto rstd = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto gamma_opt = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  auto num_groups = ValueConverter::ToInt(op_runner_info->inputs, kIndex5);
  auto dx_is_require = ValueConverter::ToBool(op_runner_info->inputs, kIndex6);
  auto dgamma_is_require = ValueConverter::ToBool(op_runner_info->inputs, kIndex7);
  auto dbeta_is_require = ValueConverter::ToBool(op_runner_info->inputs, kIndex8);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  mean = ValueConverter::ContiguousTensorValue(op_runner_info, mean);
  rstd = ValueConverter::ContiguousTensorValue(op_runner_info, rstd);
  gamma_opt = ValueConverter::ContiguousTensorValue(op_runner_info, gamma_opt);
  (void)op->Call(dy, x, mean, rstd, gamma_opt, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GroupNorm(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GroupNorm, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto num_groups = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto weight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto eps = ValueConverter::ToFloat(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(input, num_groups, weight, bias, eps);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Im2ColExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Im2ColExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto stride = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, kernel_size, dilation, padding, stride);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_IndexAddExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(IndexAddExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto index = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto source = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto alpha = ValueConverter::ToScalar(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  index = ValueConverter::ContiguousTensorValue(op_runner_info, index);
  source = ValueConverter::ContiguousTensorValue(op_runner_info, source);
  (void)op->Call(input, index, source, axis, alpha);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_IndexSelect(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(IndexSelect, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto index = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  index = ValueConverter::ContiguousTensorValue(op_runner_info, index);
  (void)op->Call(input, dim, index);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_IsClose(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(IsClose, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto rtol = ValueConverter::ToFloat(op_runner_info->inputs, kIndex2);
  auto atol = ValueConverter::ToFloat(op_runner_info->inputs, kIndex3);
  auto equal_nan = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other, rtol, atol, equal_nan);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_IsFinite(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(IsFinite, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LayerNormExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LayerNormExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto normalized_shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto weight = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto eps = ValueConverter::ToFloat(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(input, normalized_shape, weight, bias, eps);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LayerNormGradExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LayerNormGradExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto normalized_shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto variance = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  auto gamma = ValueConverter::ToTensor(op_runner_info->inputs, kIndex5);
  auto beta = ValueConverter::ToTensor(op_runner_info->inputs, kIndex6);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  mean = ValueConverter::ContiguousTensorValue(op_runner_info, mean);
  variance = ValueConverter::ContiguousTensorValue(op_runner_info, variance);
  gamma = ValueConverter::ContiguousTensorValue(op_runner_info, gamma);
  beta = ValueConverter::ContiguousTensorValue(op_runner_info, beta);
  (void)op->Call(dy, x, normalized_shape, mean, variance, gamma, beta);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LeakyReLUExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LeakyReLUExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto negative_slope = ValueConverter::ToScalar(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, negative_slope);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LeakyReLUGradExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LeakyReLUGradExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto negative_slope = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  auto is_result = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(dy, input, negative_slope, is_result);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LessEqual(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LessEqual, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Less(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Less, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LinSpaceExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LinSpaceExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto start = ValueConverter::ToScalar(op_runner_info->inputs, kIndex0);
  auto end = ValueConverter::ToScalar(op_runner_info->inputs, kIndex1);
  auto steps = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  (void)op->Call(start, end, steps, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Log(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Log, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LogicalAnd(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LogicalAnd, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  (void)op->Call(x, y);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LogicalNot(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LogicalNot, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_LogicalOr(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(LogicalOr, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  (void)op->Call(x, y);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MaskedFill(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MaskedFill, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mask = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto value = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  mask = ValueConverter::ContiguousTensorValue(op_runner_info, mask);
  value = ValueConverter::ContiguousTensorValue(op_runner_info, value);
  (void)op->Call(input_x, mask, value);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MatMulExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MatMulExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mat2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  mat2 = ValueConverter::ContiguousTensorValue(op_runner_info, mat2);
  (void)op->Call(input, mat2);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MatMul(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MatMul, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto mat2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto transpose_a = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto transpose_b = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  mat2 = ValueConverter::ContiguousTensorValue(op_runner_info, mat2);
  (void)op->Call(input, mat2, transpose_a, transpose_b);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MatrixInverseExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MatrixInverseExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Max(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Max, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MaxPoolGradWithIndices(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MaxPoolGradWithIndices, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto grad = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto argmax = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto strides = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex4);
  auto pads = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex5);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex6);
  auto ceil_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex7);
  auto argmax_type = ValueConverter::ToInt(op_runner_info->inputs, kIndex8);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  grad = ValueConverter::ContiguousTensorValue(op_runner_info, grad);
  argmax = ValueConverter::ContiguousTensorValue(op_runner_info, argmax);
  (void)op->Call(x, grad, argmax, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MaxPoolGradWithMask(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MaxPoolGradWithMask, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto grad = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto mask = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto strides = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex4);
  auto pads = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex5);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex6);
  auto ceil_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex7);
  auto argmax_type = ValueConverter::ToInt(op_runner_info->inputs, kIndex8);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  grad = ValueConverter::ContiguousTensorValue(op_runner_info, grad);
  mask = ValueConverter::ContiguousTensorValue(op_runner_info, mask);
  (void)op->Call(x, grad, mask, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MaxPoolWithIndices(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MaxPoolWithIndices, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto strides = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto pads = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  auto ceil_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  auto argmax_type = ValueConverter::ToInt(op_runner_info->inputs, kIndex6);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MaxPoolWithMask(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MaxPoolWithMask, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto kernel_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto strides = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto pads = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex3);
  auto dilation = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex4);
  auto ceil_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  auto argmax_type = ValueConverter::ToInt(op_runner_info->inputs, kIndex6);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Maximum(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Maximum, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MeanExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MeanExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto keep_dims = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis, keep_dims, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Min(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Min, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Minimum(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Minimum, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Mul(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Mul, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Mv(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Mv, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto vec = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  vec = ValueConverter::ContiguousTensorValue(op_runner_info, vec);
  (void)op->Call(input, vec);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Neg(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Neg, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NonZeroExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NonZeroExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NonZero(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NonZero, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Norm(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Norm, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto ord = ValueConverter::ToScalarOptional(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto keepdim = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex4);
  input_x = ValueConverter::ContiguousTensorValue(op_runner_info, input_x);
  (void)op->Call(input_x, ord, dim, keepdim, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NormalFloatFloat(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NormalFloatFloat, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto mean = ValueConverter::ToFloat(op_runner_info->inputs, kIndex0);
  auto std = ValueConverter::ToFloat(op_runner_info->inputs, kIndex1);
  auto size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(mean, std, size, seed, offset);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NormalFloatTensor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NormalFloatTensor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto mean = ValueConverter::ToFloat(op_runner_info->inputs, kIndex0);
  auto std = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  std = ValueConverter::ContiguousTensorValue(op_runner_info, std);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(mean, std, seed, offset);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NormalTensorFloat(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NormalTensorFloat, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto std = ValueConverter::ToFloat(op_runner_info->inputs, kIndex1);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  mean = ValueConverter::ContiguousTensorValue(op_runner_info, mean);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(mean, std, seed, offset);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NormalTensorTensor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NormalTensorTensor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto mean = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto std = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  mean = ValueConverter::ContiguousTensorValue(op_runner_info, mean);
  std = ValueConverter::ContiguousTensorValue(op_runner_info, std);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(mean, std, seed, offset);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_NotEqual(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(NotEqual, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_OneHotExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(OneHotExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto tensor = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto num_classes = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto on_value = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto off_value = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  tensor = ValueConverter::ContiguousTensorValue(op_runner_info, tensor);
  on_value = ValueConverter::ContiguousTensorValue(op_runner_info, on_value);
  off_value = ValueConverter::ContiguousTensorValue(op_runner_info, off_value);
  (void)op->Call(tensor, num_classes, on_value, off_value, axis);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_OnesLikeExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(OnesLikeExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Ones(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Ones, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex1);
  (void)op->Call(shape, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Pow(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Pow, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto exponent = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  exponent = ValueConverter::ContiguousTensorValue(op_runner_info, exponent);
  (void)op->Call(input, exponent);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ProdExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ProdExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex1);
  auto keep_dims = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis, keep_dims, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RandExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RandExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(shape, seed, offset, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RandLikeExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RandLikeExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto tensor = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  tensor = ValueConverter::ContiguousTensorValue(op_runner_info, tensor);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(tensor, seed, offset, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Reciprocal(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Reciprocal, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReduceAll(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReduceAll, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto keep_dims = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis, keep_dims);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReduceAny(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReduceAny, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto keep_dims = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, axis, keep_dims);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReflectionPad1DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReflectionPad1DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(grad_output, input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReflectionPad1D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReflectionPad1D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReflectionPad2DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReflectionPad2DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(grad_output, input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReflectionPad2D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReflectionPad2D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReflectionPad3DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReflectionPad3DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(grad_output, input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReflectionPad3D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReflectionPad3D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReluGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReluGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto y_backprop = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  y_backprop = ValueConverter::ContiguousTensorValue(op_runner_info, y_backprop);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(y_backprop, x);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReLU(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReLU, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RepeatInterleaveGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RepeatInterleaveGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto repeats = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  repeats = ValueConverter::ContiguousTensorValue(op_runner_info, repeats);
  (void)op->Call(input, repeats, dim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RepeatInterleaveInt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RepeatInterleaveInt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto repeats = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  auto output_size = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, repeats, dim, output_size);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RepeatInterleaveTensor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RepeatInterleaveTensor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto repeats = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex2);
  auto output_size = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  repeats = ValueConverter::ContiguousTensorValue(op_runner_info, repeats);
  (void)op->Call(input, repeats, dim, output_size);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReplicationPad1DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReplicationPad1DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(grad_output, input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReplicationPad1D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReplicationPad1D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReplicationPad2DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReplicationPad2DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(grad_output, input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReplicationPad2D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReplicationPad2D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReplicationPad3DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReplicationPad3DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto grad_output = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex2);
  grad_output = ValueConverter::ContiguousTensorValue(op_runner_info, grad_output);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(grad_output, input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReplicationPad3D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReplicationPad3D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto padding = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, padding);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Reshape(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Reshape, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto shape = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  (void)op->Call(input, shape);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ReverseV2(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ReverseV2, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RmsNormGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RmsNormGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto rstd = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto gamma = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  rstd = ValueConverter::ContiguousTensorValue(op_runner_info, rstd);
  gamma = ValueConverter::ContiguousTensorValue(op_runner_info, gamma);
  (void)op->Call(dy, x, rstd, gamma);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_RmsNorm(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(RmsNorm, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto gamma = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto epsilon = ValueConverter::ToFloat(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  gamma = ValueConverter::ContiguousTensorValue(op_runner_info, gamma);
  (void)op->Call(x, gamma, epsilon);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Rsqrt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Rsqrt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ScatterAddExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ScatterAddExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto index = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto src = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  index = ValueConverter::ContiguousTensorValue(op_runner_info, index);
  src = ValueConverter::ContiguousTensorValue(op_runner_info, src);
  (void)op->Call(input, dim, index, src);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Scatter(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Scatter, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto index = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto src = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto reduce = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  index = ValueConverter::ContiguousTensorValue(op_runner_info, index);
  src = ValueConverter::ContiguousTensorValue(op_runner_info, src);
  (void)op->Call(input, dim, index, src, reduce);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SearchSorted(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SearchSorted, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto sorted_sequence = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto values = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto sorter = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto right = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  sorted_sequence = ValueConverter::ContiguousTensorValue(op_runner_info, sorted_sequence);
  values = ValueConverter::ContiguousTensorValue(op_runner_info, values);
  sorter = ValueConverter::ContiguousTensorValue(op_runner_info, sorter);
  (void)op->Call(sorted_sequence, values, sorter, dtype, right);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Select(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Select, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto condition = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  condition = ValueConverter::ContiguousTensorValue(op_runner_info, condition);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(condition, input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SigmoidGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SigmoidGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(y, dy);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Sigmoid(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Sigmoid, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Sign(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Sign, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SiLUGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SiLUGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(dout, x);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SiLU(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SiLU, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Sin(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Sin, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SliceExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SliceExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto start = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto end = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  auto step = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  (void)op->Call(input, dim, start, end, step);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SoftmaxBackward(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SoftmaxBackward, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto out = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  out = ValueConverter::ContiguousTensorValue(op_runner_info, out);
  (void)op->Call(dout, out, dim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Softmax(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Softmax, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto axis = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, axis);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SoftplusExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SoftplusExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto beta = ValueConverter::ToScalar(op_runner_info->inputs, kIndex1);
  auto threshold = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, beta, threshold);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SoftplusGradExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SoftplusGradExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dout = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto beta = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  auto threshold = ValueConverter::ToScalar(op_runner_info->inputs, kIndex3);
  dout = ValueConverter::ContiguousTensorValue(op_runner_info, dout);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(dout, x, beta, threshold);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SortExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SortExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto descending = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto stable = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dim, descending, stable);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SplitTensor(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SplitTensor, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto split_int = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  (void)op->Call(input_x, split_int, axis);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SplitWithSize(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SplitWithSize, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto split_sections = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto axis = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  (void)op->Call(input_x, split_sections, axis);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Sqrt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Sqrt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Square(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Square, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_StackExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(StackExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto tensors = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  tensors = ValueConverter::ContiguousTensorValue(op_runner_info, tensors);
  (void)op->Call(tensors, dim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SubExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SubExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto alpha = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other, alpha);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Sub(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Sub, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto other = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  other = ValueConverter::ContiguousTensorValue(op_runner_info, other);
  (void)op->Call(input, other);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_SumExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(SumExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dim = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto keepdim = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dim, keepdim, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_TanhGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(TanhGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto y = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  y = ValueConverter::ContiguousTensorValue(op_runner_info, y);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(y, dy);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Tanh(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Tanh, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Tile(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Tile, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dims = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dims);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_TopkExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(TopkExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto k = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex2);
  auto largest = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  auto sorted = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, k, dim, largest, sorted);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Transpose(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Transpose, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_perm = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  (void)op->Call(input, input_perm);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Triu(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Triu, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto diagonal = ValueConverter::ToInt(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, diagonal);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UniformExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UniformExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto tensor = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto a = ValueConverter::ToScalar(op_runner_info->inputs, kIndex1);
  auto b = ValueConverter::ToScalar(op_runner_info->inputs, kIndex2);
  auto seed = ValueConverter::ToTensor(op_runner_info->inputs, kIndex3);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex4);
  tensor = ValueConverter::ContiguousTensorValue(op_runner_info, tensor);
  seed = ValueConverter::ContiguousTensorValue(op_runner_info, seed);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(tensor, a, b, seed, offset);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Unique2(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Unique2, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto sorted = ValueConverter::ToBool(op_runner_info->inputs, kIndex1);
  auto return_inverse = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto return_counts = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, sorted, return_inverse, return_counts);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UniqueDim(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UniqueDim, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto sorted = ValueConverter::ToBool(op_runner_info->inputs, kIndex1);
  auto return_inverse = ValueConverter::ToBool(op_runner_info->inputs, kIndex2);
  auto dim = ValueConverter::ToInt(op_runner_info->inputs, kIndex3);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, sorted, return_inverse, dim);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleBilinear2DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleBilinear2DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(dy, input_size, output_size, scales, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleBilinear2D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleBilinear2D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, output_size, scales, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleLinear1DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleLinear1DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(dy, input_size, output_size, scales, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleLinear1D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleLinear1D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, output_size, scales, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleNearest1DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleNearest1DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(dy, input_size, output_size, scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleNearest1D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleNearest1D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, output_size, scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleNearest2DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleNearest2DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(dy, input_size, output_size, scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleNearest2D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleNearest2D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, output_size, scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleNearest3DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleNearest3DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(dy, input_size, output_size, scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleNearest3D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleNearest3D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, output_size, scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleTrilinear3DGrad(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleTrilinear3DGrad, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto dy = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto input_size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex4);
  dy = ValueConverter::ContiguousTensorValue(op_runner_info, dy);
  (void)op->Call(dy, input_size, output_size, scales, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_UpsampleTrilinear3D(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(UpsampleTrilinear3D, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto output_size = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex1);
  auto scales = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto align_corners = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  (void)op->Call(x, output_size, scales, align_corners);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_ZerosLikeExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(ZerosLikeExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto input = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex1);
  input = ValueConverter::ContiguousTensorValue(op_runner_info, input);
  (void)op->Call(input, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_Zeros(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Zeros, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto size = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto dtype = ValueConverter::ToIntOptional(op_runner_info->inputs, kIndex1);
  (void)op->Call(size, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_DynamicQuantExt(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(DynamicQuantExt, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto smooth_scales = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex1);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  smooth_scales = ValueConverter::ContiguousTensorValue(op_runner_info, smooth_scales);
  (void)op->Call(x, smooth_scales);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_GroupedMatmul(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(GroupedMatmul, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  auto weight = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex1);
  auto bias = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex2);
  auto scale = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex3);
  auto offset = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex4);
  auto antiquant_scale = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex5);
  auto antiquant_offset = ValueConverter::ToValueTupleOptional(op_runner_info->inputs, kIndex6);
  auto group_list = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex7);
  auto split_item = ValueConverter::ToInt(op_runner_info->inputs, kIndex8);
  auto group_type = ValueConverter::ToInt(op_runner_info->inputs, kIndex9);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  scale = ValueConverter::ContiguousTensorValue(op_runner_info, scale);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  antiquant_scale = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_scale);
  antiquant_offset = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_offset);
  group_list = ValueConverter::ContiguousTensorValue(op_runner_info, group_list);
  (void)op->Call(x, weight, bias, scale, offset, antiquant_scale, antiquant_offset, group_list, split_item, group_type);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_MoeFinalizeRouting(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(MoeFinalizeRouting, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto expanded_x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x1 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto x2 = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex2);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto scales = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto expanded_row_idx = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex5);
  auto expanded_expert_idx = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex6);
  expanded_x = ValueConverter::ContiguousTensorValue(op_runner_info, expanded_x);
  x1 = ValueConverter::ContiguousTensorValue(op_runner_info, x1);
  x2 = ValueConverter::ContiguousTensorValue(op_runner_info, x2);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  scales = ValueConverter::ContiguousTensorValue(op_runner_info, scales);
  expanded_row_idx = ValueConverter::ContiguousTensorValue(op_runner_info, expanded_row_idx);
  expanded_expert_idx = ValueConverter::ContiguousTensorValue(op_runner_info, expanded_expert_idx);
  (void)op->Call(expanded_x, x1, x2, bias, scales, expanded_row_idx, expanded_expert_idx);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_QuantBatchMatmul(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(QuantBatchMatmul, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x1 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto x2 = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto scale = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto offset = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto transpose_x1 = ValueConverter::ToBool(op_runner_info->inputs, kIndex5);
  auto transpose_x2 = ValueConverter::ToBool(op_runner_info->inputs, kIndex6);
  auto dtype = ValueConverter::ToInt(op_runner_info->inputs, kIndex7);
  x1 = ValueConverter::ContiguousTensorValue(op_runner_info, x1);
  x2 = ValueConverter::ContiguousTensorValue(op_runner_info, x2);
  scale = ValueConverter::ContiguousTensorValue(op_runner_info, scale);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(x1, x2, scale, offset, bias, transpose_x1, transpose_x2, dtype);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_QuantV2(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(QuantV2, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto scale = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto offset = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto sqrt_mode = ValueConverter::ToBool(op_runner_info->inputs, kIndex3);
  auto rounding_mode = ValueConverter::ToInt(op_runner_info->inputs, kIndex4);
  auto dst_type = ValueConverter::ToInt(op_runner_info->inputs, kIndex5);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  scale = ValueConverter::ContiguousTensorValue(op_runner_info, scale);
  offset = ValueConverter::ContiguousTensorValue(op_runner_info, offset);
  (void)op->Call(x, scale, offset, sqrt_mode, rounding_mode, dst_type);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

void Pyboost_WeightQuantBatchMatmul(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(WeightQuantBatchMatmul, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto x = ValueConverter::ToTensor(op_runner_info->inputs, kIndex0);
  auto weight = ValueConverter::ToTensor(op_runner_info->inputs, kIndex1);
  auto antiquant_scale = ValueConverter::ToTensor(op_runner_info->inputs, kIndex2);
  auto antiquant_offset = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex3);
  auto quant_scale = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex4);
  auto quant_offset = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex5);
  auto bias = ValueConverter::ToTensorOptional(op_runner_info->inputs, kIndex6);
  auto transpose_x = ValueConverter::ToBool(op_runner_info->inputs, kIndex7);
  auto transpose_weight = ValueConverter::ToBool(op_runner_info->inputs, kIndex8);
  auto antiquant_group_size = ValueConverter::ToInt(op_runner_info->inputs, kIndex9);
  x = ValueConverter::ContiguousTensorValue(op_runner_info, x);
  weight = ValueConverter::ContiguousTensorValue(op_runner_info, weight);
  antiquant_scale = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_scale);
  antiquant_offset = ValueConverter::ContiguousTensorValue(op_runner_info, antiquant_offset);
  quant_scale = ValueConverter::ContiguousTensorValue(op_runner_info, quant_scale);
  quant_offset = ValueConverter::ContiguousTensorValue(op_runner_info, quant_offset);
  bias = ValueConverter::ContiguousTensorValue(op_runner_info, bias);
  (void)op->Call(x, weight, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x, transpose_weight, antiquant_group_size);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}

MS_REG_PYBOOST_GRAD_OP(Abs, mindspore::runtime::Pyboost_Abs);
MS_REG_PYBOOST_GRAD_OP(AdamW, mindspore::runtime::Pyboost_AdamW);
MS_REG_PYBOOST_GRAD_OP(AddExt, mindspore::runtime::Pyboost_AddExt);
MS_REG_PYBOOST_GRAD_OP(AddLayerNormV2, mindspore::runtime::Pyboost_AddLayerNormV2);
MS_REG_PYBOOST_GRAD_OP(Add, mindspore::runtime::Pyboost_Add);
MS_REG_PYBOOST_GRAD_OP(Addmm, mindspore::runtime::Pyboost_Addmm);
MS_REG_PYBOOST_GRAD_OP(Arange, mindspore::runtime::Pyboost_Arange);
MS_REG_PYBOOST_GRAD_OP(ArgMaxExt, mindspore::runtime::Pyboost_ArgMaxExt);
MS_REG_PYBOOST_GRAD_OP(ArgMaxWithValue, mindspore::runtime::Pyboost_ArgMaxWithValue);
MS_REG_PYBOOST_GRAD_OP(ArgMinWithValue, mindspore::runtime::Pyboost_ArgMinWithValue);
MS_REG_PYBOOST_GRAD_OP(Atan2Ext, mindspore::runtime::Pyboost_Atan2Ext);
MS_REG_PYBOOST_GRAD_OP(AvgPool2DGrad, mindspore::runtime::Pyboost_AvgPool2DGrad);
MS_REG_PYBOOST_GRAD_OP(AvgPool2D, mindspore::runtime::Pyboost_AvgPool2D);
MS_REG_PYBOOST_GRAD_OP(BatchMatMul, mindspore::runtime::Pyboost_BatchMatMul);
MS_REG_PYBOOST_GRAD_OP(BatchNormExt, mindspore::runtime::Pyboost_BatchNormExt);
MS_REG_PYBOOST_GRAD_OP(BatchNormGradExt, mindspore::runtime::Pyboost_BatchNormGradExt);
MS_REG_PYBOOST_GRAD_OP(BinaryCrossEntropyGrad, mindspore::runtime::Pyboost_BinaryCrossEntropyGrad);
MS_REG_PYBOOST_GRAD_OP(BinaryCrossEntropy, mindspore::runtime::Pyboost_BinaryCrossEntropy);
MS_REG_PYBOOST_GRAD_OP(BinaryCrossEntropyWithLogitsBackward, mindspore::runtime::Pyboost_BinaryCrossEntropyWithLogitsBackward);
MS_REG_PYBOOST_GRAD_OP(BCEWithLogitsLoss, mindspore::runtime::Pyboost_BCEWithLogitsLoss);
MS_REG_PYBOOST_GRAD_OP(BatchMatMulExt, mindspore::runtime::Pyboost_BatchMatMulExt);
MS_REG_PYBOOST_GRAD_OP(BroadcastTo, mindspore::runtime::Pyboost_BroadcastTo);
MS_REG_PYBOOST_GRAD_OP(Cast, mindspore::runtime::Pyboost_Cast);
MS_REG_PYBOOST_GRAD_OP(Ceil, mindspore::runtime::Pyboost_Ceil);
MS_REG_PYBOOST_GRAD_OP(Chunk, mindspore::runtime::Pyboost_Chunk);
MS_REG_PYBOOST_GRAD_OP(ClampScalar, mindspore::runtime::Pyboost_ClampScalar);
MS_REG_PYBOOST_GRAD_OP(ClampTensor, mindspore::runtime::Pyboost_ClampTensor);
MS_REG_PYBOOST_GRAD_OP(Col2ImExt, mindspore::runtime::Pyboost_Col2ImExt);
MS_REG_PYBOOST_GRAD_OP(Col2ImGrad, mindspore::runtime::Pyboost_Col2ImGrad);
MS_REG_PYBOOST_GRAD_OP(Concat, mindspore::runtime::Pyboost_Concat);
MS_REG_PYBOOST_GRAD_OP(ConstantPadND, mindspore::runtime::Pyboost_ConstantPadND);
MS_REG_PYBOOST_GRAD_OP(Contiguous, mindspore::runtime::Pyboost_Contiguous);
MS_REG_PYBOOST_GRAD_OP(ConvolutionGrad, mindspore::runtime::Pyboost_ConvolutionGrad);
MS_REG_PYBOOST_GRAD_OP(Convolution, mindspore::runtime::Pyboost_Convolution);
MS_REG_PYBOOST_GRAD_OP(Copy, mindspore::runtime::Pyboost_Copy);
MS_REG_PYBOOST_GRAD_OP(Cos, mindspore::runtime::Pyboost_Cos);
MS_REG_PYBOOST_GRAD_OP(CumsumExt, mindspore::runtime::Pyboost_CumsumExt);
MS_REG_PYBOOST_GRAD_OP(Dense, mindspore::runtime::Pyboost_Dense);
MS_REG_PYBOOST_GRAD_OP(Div, mindspore::runtime::Pyboost_Div);
MS_REG_PYBOOST_GRAD_OP(DivMod, mindspore::runtime::Pyboost_DivMod);
MS_REG_PYBOOST_GRAD_OP(Dot, mindspore::runtime::Pyboost_Dot);
MS_REG_PYBOOST_GRAD_OP(DropoutDoMaskExt, mindspore::runtime::Pyboost_DropoutDoMaskExt);
MS_REG_PYBOOST_GRAD_OP(DropoutExt, mindspore::runtime::Pyboost_DropoutExt);
MS_REG_PYBOOST_GRAD_OP(DropoutGenMaskExt, mindspore::runtime::Pyboost_DropoutGenMaskExt);
MS_REG_PYBOOST_GRAD_OP(DropoutGradExt, mindspore::runtime::Pyboost_DropoutGradExt);
MS_REG_PYBOOST_GRAD_OP(EluExt, mindspore::runtime::Pyboost_EluExt);
MS_REG_PYBOOST_GRAD_OP(EluGradExt, mindspore::runtime::Pyboost_EluGradExt);
MS_REG_PYBOOST_GRAD_OP(EmbeddingDenseBackward, mindspore::runtime::Pyboost_EmbeddingDenseBackward);
MS_REG_PYBOOST_GRAD_OP(Embedding, mindspore::runtime::Pyboost_Embedding);
MS_REG_PYBOOST_GRAD_OP(Equal, mindspore::runtime::Pyboost_Equal);
MS_REG_PYBOOST_GRAD_OP(Erf, mindspore::runtime::Pyboost_Erf);
MS_REG_PYBOOST_GRAD_OP(Erfinv, mindspore::runtime::Pyboost_Erfinv);
MS_REG_PYBOOST_GRAD_OP(Exp, mindspore::runtime::Pyboost_Exp);
MS_REG_PYBOOST_GRAD_OP(Eye, mindspore::runtime::Pyboost_Eye);
MS_REG_PYBOOST_GRAD_OP(FFNExt, mindspore::runtime::Pyboost_FFNExt);
MS_REG_PYBOOST_GRAD_OP(FillScalar, mindspore::runtime::Pyboost_FillScalar);
MS_REG_PYBOOST_GRAD_OP(FillTensor, mindspore::runtime::Pyboost_FillTensor);
MS_REG_PYBOOST_GRAD_OP(FlashAttentionScoreGrad, mindspore::runtime::Pyboost_FlashAttentionScoreGrad);
MS_REG_PYBOOST_GRAD_OP(FlashAttentionScore, mindspore::runtime::Pyboost_FlashAttentionScore);
MS_REG_PYBOOST_GRAD_OP(FlattenExt, mindspore::runtime::Pyboost_FlattenExt);
MS_REG_PYBOOST_GRAD_OP(Floor, mindspore::runtime::Pyboost_Floor);
MS_REG_PYBOOST_GRAD_OP(GatherDGradV2, mindspore::runtime::Pyboost_GatherDGradV2);
MS_REG_PYBOOST_GRAD_OP(GatherD, mindspore::runtime::Pyboost_GatherD);
MS_REG_PYBOOST_GRAD_OP(GeLUGrad, mindspore::runtime::Pyboost_GeLUGrad);
MS_REG_PYBOOST_GRAD_OP(GeLU, mindspore::runtime::Pyboost_GeLU);
MS_REG_PYBOOST_GRAD_OP(Generator, mindspore::runtime::Pyboost_Generator);
MS_REG_PYBOOST_GRAD_OP(GreaterEqual, mindspore::runtime::Pyboost_GreaterEqual);
MS_REG_PYBOOST_GRAD_OP(Greater, mindspore::runtime::Pyboost_Greater);
MS_REG_PYBOOST_GRAD_OP(GridSampler2DGrad, mindspore::runtime::Pyboost_GridSampler2DGrad);
MS_REG_PYBOOST_GRAD_OP(GridSampler2D, mindspore::runtime::Pyboost_GridSampler2D);
MS_REG_PYBOOST_GRAD_OP(GridSampler3DGrad, mindspore::runtime::Pyboost_GridSampler3DGrad);
MS_REG_PYBOOST_GRAD_OP(GridSampler3D, mindspore::runtime::Pyboost_GridSampler3D);
MS_REG_PYBOOST_GRAD_OP(GroupNormGrad, mindspore::runtime::Pyboost_GroupNormGrad);
MS_REG_PYBOOST_GRAD_OP(GroupNorm, mindspore::runtime::Pyboost_GroupNorm);
MS_REG_PYBOOST_GRAD_OP(Im2ColExt, mindspore::runtime::Pyboost_Im2ColExt);
MS_REG_PYBOOST_GRAD_OP(IndexAddExt, mindspore::runtime::Pyboost_IndexAddExt);
MS_REG_PYBOOST_GRAD_OP(IndexSelect, mindspore::runtime::Pyboost_IndexSelect);
MS_REG_PYBOOST_GRAD_OP(IsClose, mindspore::runtime::Pyboost_IsClose);
MS_REG_PYBOOST_GRAD_OP(IsFinite, mindspore::runtime::Pyboost_IsFinite);
MS_REG_PYBOOST_GRAD_OP(LayerNormExt, mindspore::runtime::Pyboost_LayerNormExt);
MS_REG_PYBOOST_GRAD_OP(LayerNormGradExt, mindspore::runtime::Pyboost_LayerNormGradExt);
MS_REG_PYBOOST_GRAD_OP(LeakyReLUExt, mindspore::runtime::Pyboost_LeakyReLUExt);
MS_REG_PYBOOST_GRAD_OP(LeakyReLUGradExt, mindspore::runtime::Pyboost_LeakyReLUGradExt);
MS_REG_PYBOOST_GRAD_OP(LessEqual, mindspore::runtime::Pyboost_LessEqual);
MS_REG_PYBOOST_GRAD_OP(Less, mindspore::runtime::Pyboost_Less);
MS_REG_PYBOOST_GRAD_OP(LinSpaceExt, mindspore::runtime::Pyboost_LinSpaceExt);
MS_REG_PYBOOST_GRAD_OP(Log, mindspore::runtime::Pyboost_Log);
MS_REG_PYBOOST_GRAD_OP(LogicalAnd, mindspore::runtime::Pyboost_LogicalAnd);
MS_REG_PYBOOST_GRAD_OP(LogicalNot, mindspore::runtime::Pyboost_LogicalNot);
MS_REG_PYBOOST_GRAD_OP(LogicalOr, mindspore::runtime::Pyboost_LogicalOr);
MS_REG_PYBOOST_GRAD_OP(MaskedFill, mindspore::runtime::Pyboost_MaskedFill);
MS_REG_PYBOOST_GRAD_OP(MatMulExt, mindspore::runtime::Pyboost_MatMulExt);
MS_REG_PYBOOST_GRAD_OP(MatMul, mindspore::runtime::Pyboost_MatMul);
MS_REG_PYBOOST_GRAD_OP(MatrixInverseExt, mindspore::runtime::Pyboost_MatrixInverseExt);
MS_REG_PYBOOST_GRAD_OP(Max, mindspore::runtime::Pyboost_Max);
MS_REG_PYBOOST_GRAD_OP(MaxPoolGradWithIndices, mindspore::runtime::Pyboost_MaxPoolGradWithIndices);
MS_REG_PYBOOST_GRAD_OP(MaxPoolGradWithMask, mindspore::runtime::Pyboost_MaxPoolGradWithMask);
MS_REG_PYBOOST_GRAD_OP(MaxPoolWithIndices, mindspore::runtime::Pyboost_MaxPoolWithIndices);
MS_REG_PYBOOST_GRAD_OP(MaxPoolWithMask, mindspore::runtime::Pyboost_MaxPoolWithMask);
MS_REG_PYBOOST_GRAD_OP(Maximum, mindspore::runtime::Pyboost_Maximum);
MS_REG_PYBOOST_GRAD_OP(MeanExt, mindspore::runtime::Pyboost_MeanExt);
MS_REG_PYBOOST_GRAD_OP(Min, mindspore::runtime::Pyboost_Min);
MS_REG_PYBOOST_GRAD_OP(Minimum, mindspore::runtime::Pyboost_Minimum);
MS_REG_PYBOOST_GRAD_OP(Mul, mindspore::runtime::Pyboost_Mul);
MS_REG_PYBOOST_GRAD_OP(Mv, mindspore::runtime::Pyboost_Mv);
MS_REG_PYBOOST_GRAD_OP(Neg, mindspore::runtime::Pyboost_Neg);
MS_REG_PYBOOST_GRAD_OP(NonZeroExt, mindspore::runtime::Pyboost_NonZeroExt);
MS_REG_PYBOOST_GRAD_OP(NonZero, mindspore::runtime::Pyboost_NonZero);
MS_REG_PYBOOST_GRAD_OP(Norm, mindspore::runtime::Pyboost_Norm);
MS_REG_PYBOOST_GRAD_OP(NormalFloatFloat, mindspore::runtime::Pyboost_NormalFloatFloat);
MS_REG_PYBOOST_GRAD_OP(NormalFloatTensor, mindspore::runtime::Pyboost_NormalFloatTensor);
MS_REG_PYBOOST_GRAD_OP(NormalTensorFloat, mindspore::runtime::Pyboost_NormalTensorFloat);
MS_REG_PYBOOST_GRAD_OP(NormalTensorTensor, mindspore::runtime::Pyboost_NormalTensorTensor);
MS_REG_PYBOOST_GRAD_OP(NotEqual, mindspore::runtime::Pyboost_NotEqual);
MS_REG_PYBOOST_GRAD_OP(OneHotExt, mindspore::runtime::Pyboost_OneHotExt);
MS_REG_PYBOOST_GRAD_OP(OnesLikeExt, mindspore::runtime::Pyboost_OnesLikeExt);
MS_REG_PYBOOST_GRAD_OP(Ones, mindspore::runtime::Pyboost_Ones);
MS_REG_PYBOOST_GRAD_OP(Pow, mindspore::runtime::Pyboost_Pow);
MS_REG_PYBOOST_GRAD_OP(ProdExt, mindspore::runtime::Pyboost_ProdExt);
MS_REG_PYBOOST_GRAD_OP(RandExt, mindspore::runtime::Pyboost_RandExt);
MS_REG_PYBOOST_GRAD_OP(RandLikeExt, mindspore::runtime::Pyboost_RandLikeExt);
MS_REG_PYBOOST_GRAD_OP(Reciprocal, mindspore::runtime::Pyboost_Reciprocal);
MS_REG_PYBOOST_GRAD_OP(ReduceAll, mindspore::runtime::Pyboost_ReduceAll);
MS_REG_PYBOOST_GRAD_OP(ReduceAny, mindspore::runtime::Pyboost_ReduceAny);
MS_REG_PYBOOST_GRAD_OP(ReflectionPad1DGrad, mindspore::runtime::Pyboost_ReflectionPad1DGrad);
MS_REG_PYBOOST_GRAD_OP(ReflectionPad1D, mindspore::runtime::Pyboost_ReflectionPad1D);
MS_REG_PYBOOST_GRAD_OP(ReflectionPad2DGrad, mindspore::runtime::Pyboost_ReflectionPad2DGrad);
MS_REG_PYBOOST_GRAD_OP(ReflectionPad2D, mindspore::runtime::Pyboost_ReflectionPad2D);
MS_REG_PYBOOST_GRAD_OP(ReflectionPad3DGrad, mindspore::runtime::Pyboost_ReflectionPad3DGrad);
MS_REG_PYBOOST_GRAD_OP(ReflectionPad3D, mindspore::runtime::Pyboost_ReflectionPad3D);
MS_REG_PYBOOST_GRAD_OP(ReluGrad, mindspore::runtime::Pyboost_ReluGrad);
MS_REG_PYBOOST_GRAD_OP(ReLU, mindspore::runtime::Pyboost_ReLU);
MS_REG_PYBOOST_GRAD_OP(RepeatInterleaveGrad, mindspore::runtime::Pyboost_RepeatInterleaveGrad);
MS_REG_PYBOOST_GRAD_OP(RepeatInterleaveInt, mindspore::runtime::Pyboost_RepeatInterleaveInt);
MS_REG_PYBOOST_GRAD_OP(RepeatInterleaveTensor, mindspore::runtime::Pyboost_RepeatInterleaveTensor);
MS_REG_PYBOOST_GRAD_OP(ReplicationPad1DGrad, mindspore::runtime::Pyboost_ReplicationPad1DGrad);
MS_REG_PYBOOST_GRAD_OP(ReplicationPad1D, mindspore::runtime::Pyboost_ReplicationPad1D);
MS_REG_PYBOOST_GRAD_OP(ReplicationPad2DGrad, mindspore::runtime::Pyboost_ReplicationPad2DGrad);
MS_REG_PYBOOST_GRAD_OP(ReplicationPad2D, mindspore::runtime::Pyboost_ReplicationPad2D);
MS_REG_PYBOOST_GRAD_OP(ReplicationPad3DGrad, mindspore::runtime::Pyboost_ReplicationPad3DGrad);
MS_REG_PYBOOST_GRAD_OP(ReplicationPad3D, mindspore::runtime::Pyboost_ReplicationPad3D);
MS_REG_PYBOOST_GRAD_OP(Reshape, mindspore::runtime::Pyboost_Reshape);
MS_REG_PYBOOST_GRAD_OP(ReverseV2, mindspore::runtime::Pyboost_ReverseV2);
MS_REG_PYBOOST_GRAD_OP(RmsNormGrad, mindspore::runtime::Pyboost_RmsNormGrad);
MS_REG_PYBOOST_GRAD_OP(RmsNorm, mindspore::runtime::Pyboost_RmsNorm);
MS_REG_PYBOOST_GRAD_OP(Rsqrt, mindspore::runtime::Pyboost_Rsqrt);
MS_REG_PYBOOST_GRAD_OP(ScatterAddExt, mindspore::runtime::Pyboost_ScatterAddExt);
MS_REG_PYBOOST_GRAD_OP(Scatter, mindspore::runtime::Pyboost_Scatter);
MS_REG_PYBOOST_GRAD_OP(SearchSorted, mindspore::runtime::Pyboost_SearchSorted);
MS_REG_PYBOOST_GRAD_OP(Select, mindspore::runtime::Pyboost_Select);
MS_REG_PYBOOST_GRAD_OP(SigmoidGrad, mindspore::runtime::Pyboost_SigmoidGrad);
MS_REG_PYBOOST_GRAD_OP(Sigmoid, mindspore::runtime::Pyboost_Sigmoid);
MS_REG_PYBOOST_GRAD_OP(Sign, mindspore::runtime::Pyboost_Sign);
MS_REG_PYBOOST_GRAD_OP(SiLUGrad, mindspore::runtime::Pyboost_SiLUGrad);
MS_REG_PYBOOST_GRAD_OP(SiLU, mindspore::runtime::Pyboost_SiLU);
MS_REG_PYBOOST_GRAD_OP(Sin, mindspore::runtime::Pyboost_Sin);
MS_REG_PYBOOST_GRAD_OP(SliceExt, mindspore::runtime::Pyboost_SliceExt);
MS_REG_PYBOOST_GRAD_OP(SoftmaxBackward, mindspore::runtime::Pyboost_SoftmaxBackward);
MS_REG_PYBOOST_GRAD_OP(Softmax, mindspore::runtime::Pyboost_Softmax);
MS_REG_PYBOOST_GRAD_OP(SoftplusExt, mindspore::runtime::Pyboost_SoftplusExt);
MS_REG_PYBOOST_GRAD_OP(SoftplusGradExt, mindspore::runtime::Pyboost_SoftplusGradExt);
MS_REG_PYBOOST_GRAD_OP(SortExt, mindspore::runtime::Pyboost_SortExt);
MS_REG_PYBOOST_GRAD_OP(SplitTensor, mindspore::runtime::Pyboost_SplitTensor);
MS_REG_PYBOOST_GRAD_OP(SplitWithSize, mindspore::runtime::Pyboost_SplitWithSize);
MS_REG_PYBOOST_GRAD_OP(Sqrt, mindspore::runtime::Pyboost_Sqrt);
MS_REG_PYBOOST_GRAD_OP(Square, mindspore::runtime::Pyboost_Square);
MS_REG_PYBOOST_GRAD_OP(StackExt, mindspore::runtime::Pyboost_StackExt);
MS_REG_PYBOOST_GRAD_OP(SubExt, mindspore::runtime::Pyboost_SubExt);
MS_REG_PYBOOST_GRAD_OP(Sub, mindspore::runtime::Pyboost_Sub);
MS_REG_PYBOOST_GRAD_OP(SumExt, mindspore::runtime::Pyboost_SumExt);
MS_REG_PYBOOST_GRAD_OP(TanhGrad, mindspore::runtime::Pyboost_TanhGrad);
MS_REG_PYBOOST_GRAD_OP(Tanh, mindspore::runtime::Pyboost_Tanh);
MS_REG_PYBOOST_GRAD_OP(Tile, mindspore::runtime::Pyboost_Tile);
MS_REG_PYBOOST_GRAD_OP(TopkExt, mindspore::runtime::Pyboost_TopkExt);
MS_REG_PYBOOST_GRAD_OP(Transpose, mindspore::runtime::Pyboost_Transpose);
MS_REG_PYBOOST_GRAD_OP(Triu, mindspore::runtime::Pyboost_Triu);
MS_REG_PYBOOST_GRAD_OP(UniformExt, mindspore::runtime::Pyboost_UniformExt);
MS_REG_PYBOOST_GRAD_OP(Unique2, mindspore::runtime::Pyboost_Unique2);
MS_REG_PYBOOST_GRAD_OP(UniqueDim, mindspore::runtime::Pyboost_UniqueDim);
MS_REG_PYBOOST_GRAD_OP(UpsampleBilinear2DGrad, mindspore::runtime::Pyboost_UpsampleBilinear2DGrad);
MS_REG_PYBOOST_GRAD_OP(UpsampleBilinear2D, mindspore::runtime::Pyboost_UpsampleBilinear2D);
MS_REG_PYBOOST_GRAD_OP(UpsampleLinear1DGrad, mindspore::runtime::Pyboost_UpsampleLinear1DGrad);
MS_REG_PYBOOST_GRAD_OP(UpsampleLinear1D, mindspore::runtime::Pyboost_UpsampleLinear1D);
MS_REG_PYBOOST_GRAD_OP(UpsampleNearest1DGrad, mindspore::runtime::Pyboost_UpsampleNearest1DGrad);
MS_REG_PYBOOST_GRAD_OP(UpsampleNearest1D, mindspore::runtime::Pyboost_UpsampleNearest1D);
MS_REG_PYBOOST_GRAD_OP(UpsampleNearest2DGrad, mindspore::runtime::Pyboost_UpsampleNearest2DGrad);
MS_REG_PYBOOST_GRAD_OP(UpsampleNearest2D, mindspore::runtime::Pyboost_UpsampleNearest2D);
MS_REG_PYBOOST_GRAD_OP(UpsampleNearest3DGrad, mindspore::runtime::Pyboost_UpsampleNearest3DGrad);
MS_REG_PYBOOST_GRAD_OP(UpsampleNearest3D, mindspore::runtime::Pyboost_UpsampleNearest3D);
MS_REG_PYBOOST_GRAD_OP(UpsampleTrilinear3DGrad, mindspore::runtime::Pyboost_UpsampleTrilinear3DGrad);
MS_REG_PYBOOST_GRAD_OP(UpsampleTrilinear3D, mindspore::runtime::Pyboost_UpsampleTrilinear3D);
MS_REG_PYBOOST_GRAD_OP(ZerosLikeExt, mindspore::runtime::Pyboost_ZerosLikeExt);
MS_REG_PYBOOST_GRAD_OP(Zeros, mindspore::runtime::Pyboost_Zeros);
MS_REG_PYBOOST_GRAD_OP(DynamicQuantExt, mindspore::runtime::Pyboost_DynamicQuantExt);
MS_REG_PYBOOST_GRAD_OP(GroupedMatmul, mindspore::runtime::Pyboost_GroupedMatmul);
MS_REG_PYBOOST_GRAD_OP(MoeFinalizeRouting, mindspore::runtime::Pyboost_MoeFinalizeRouting);
MS_REG_PYBOOST_GRAD_OP(QuantBatchMatmul, mindspore::runtime::Pyboost_QuantBatchMatmul);
MS_REG_PYBOOST_GRAD_OP(QuantV2, mindspore::runtime::Pyboost_QuantV2);
MS_REG_PYBOOST_GRAD_OP(WeightQuantBatchMatmul, mindspore::runtime::Pyboost_WeightQuantBatchMatmul);

} // namespace mindspore::pynative
