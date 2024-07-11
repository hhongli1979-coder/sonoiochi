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
#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/forward/forward.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pipeline/jit/ps/parse/data_converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "mindspore/core/ops/auto_generate/gen_ops_def.h"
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
#include "kernel/pyboost/auto_generate/elu.h"
#include "kernel/pyboost/auto_generate/embedding_dense_backward.h"
#include "kernel/pyboost/auto_generate/embedding.h"
#include "kernel/pyboost/auto_generate/equal.h"
#include "kernel/pyboost/auto_generate/erf.h"
#include "kernel/pyboost/auto_generate/erfinv.h"
#include "kernel/pyboost/auto_generate/exp.h"
#include "kernel/pyboost/auto_generate/expand_dims.h"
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
#include "kernel/pyboost/auto_generate/identity.h"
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
#include "kernel/pyboost/auto_generate/unstack_ext.h"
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
#include "kernel/pyboost/auto_generate/view.h"
#include "kernel/pyboost/auto_generate/zeros_like_ext.h"
#include "kernel/pyboost/auto_generate/zeros.h"
#include "kernel/pyboost/auto_generate/dynamic_quant_ext.h"
#include "kernel/pyboost/auto_generate/fused_infer_attention_score.h"
#include "kernel/pyboost/auto_generate/grouped_matmul.h"
#include "kernel/pyboost/auto_generate/moe_finalize_routing.h"
#include "kernel/pyboost/auto_generate/quant_batch_matmul.h"
#include "kernel/pyboost/auto_generate/quant_v2.h"
#include "kernel/pyboost/auto_generate/weight_quant_batch_matmul.h"

namespace mindspore::pynative {
py::object Pyboost_Abs_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Abs start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAbs.signatures_;
    static Converter converter(&ops::gAbs);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Abs start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Abs, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Abs end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Abs end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Abs(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Abs_Base(prim, args[1]);
}

class AbsPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AbsPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AbsPrimAdapter() = default;
   std::string name() override { return "Abs"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Abs", false, true);
     return Pyboost_Abs_Base(prim::kPrimAbs, args);
   }
};


py::object Pyboost_AdamW_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_AdamW start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAdamW.signatures_;
    static Converter converter(&ops::gAdamW);
    converter.Parse(args);
    auto var = converter.ToTensor(args, kIndex0);
    auto m = converter.ToTensor(args, kIndex1);
    auto v = converter.ToTensor(args, kIndex2);
    auto max_v = converter.ToTensor(args, kIndex3);
    auto gradient = converter.ToTensor(args, kIndex4);
    auto step = converter.ToTensor(args, kIndex5);
    auto lr = converter.ToFloat(args, kIndex6);
    auto beta1 = converter.ToFloat(args, kIndex7);
    auto beta2 = converter.ToFloat(args, kIndex8);
    auto decay = converter.ToFloat(args, kIndex9);
    auto eps = converter.ToFloat(args, kIndex10);
    auto amsgrad = converter.ToBool(args, kIndex11);
    auto maximize = converter.ToBool(args, kIndex12);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [var, m, v, max_v, gradient, step, lr, beta1, beta2, decay, eps, amsgrad, maximize](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_AdamW start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto var_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(var, true, op_run_info->requires_grad);
          auto m_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(m, true, op_run_info->requires_grad);
          auto v_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(v, true, op_run_info->requires_grad);
          auto max_v_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(max_v, true, op_run_info->requires_grad);
          auto gradient_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(gradient, true, op_run_info->requires_grad);
          auto step_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(step, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(AdamW, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{1, 2, 3}, {6, 7, 8, 10, 9}, {0, 4}};
          auto [cast_var_tensor, cast_m_tensor, cast_v_tensor, cast_max_v_tensor, cast_gradient_tensor, cast_step_tensor, cast_lr, cast_beta1, cast_beta2, cast_decay, cast_eps, cast_amsgrad, cast_maximize] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<3>(op_run_info, same_type_table, var_tensor, m_tensor, v_tensor, max_v_tensor, gradient_tensor, step_tensor, lr, beta1, beta2, decay, eps, amsgrad, maximize);

          // Run op
          (void)op->Call(cast_var_tensor, cast_m_tensor, cast_v_tensor, cast_max_v_tensor, cast_gradient_tensor, cast_step_tensor, cast_lr, cast_beta1, cast_beta2, cast_decay, cast_eps, cast_amsgrad, cast_maximize);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_var_tensor, cast_m_tensor, cast_v_tensor, cast_max_v_tensor, cast_gradient_tensor, cast_step_tensor, cast_lr, cast_beta1, cast_beta2, cast_decay, cast_eps, cast_amsgrad, cast_maximize});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_var_tensor, cast_m_tensor, cast_v_tensor, cast_max_v_tensor, cast_gradient_tensor, cast_step_tensor, cast_lr, cast_beta1, cast_beta2, cast_decay, cast_eps, cast_amsgrad, cast_maximize});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_AdamW end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_AdamW end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_AdamW(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_AdamW_Base(prim, args[1]);
}

class AdamWPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AdamWPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AdamWPrimAdapter() = default;
   std::string name() override { return "AdamW"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "AdamW", false, true);
     return Pyboost_AdamW_Base(prim::kPrimAdamW, args);
   }
};


py::object Pyboost_AddExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_AddExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAddExt.signatures_;
    static Converter converter(&ops::gAddExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);
    auto alpha = converter.ToScalar(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_AddExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(AddExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}, {2}};
          auto [cast_input_tensor, cast_other_tensor, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<2>(op_run_info, same_type_table, input_tensor, other_tensor, alpha);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_AddExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_AddExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_AddExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_AddExt_Base(prim, args[1]);
}

class AddExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AddExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AddExtPrimAdapter() = default;
   std::string name() override { return "AddExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "AddExt", false, true);
     return Pyboost_AddExt_Base(prim::kPrimAddExt, args);
   }
};


py::object Pyboost_AddLayerNormV2_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_AddLayerNormV2 start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAddLayerNormV2.signatures_;
    static Converter converter(&ops::gAddLayerNormV2);
    converter.Parse(args);
    auto x1 = converter.ToTensor(args, kIndex0);
    auto x2 = converter.ToTensor(args, kIndex1);
    auto gamma = converter.ToTensor(args, kIndex2);
    auto beta = converter.ToTensor(args, kIndex3);
    auto epsilon = converter.ToFloat(args, kIndex4);
    auto additionalOut = converter.ToBool(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x1, x2, gamma, beta, epsilon, additionalOut](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_AddLayerNormV2 start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x1_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x1, true, op_run_info->requires_grad);
          auto x2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x2, true, op_run_info->requires_grad);
          auto gamma_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(gamma, true, op_run_info->requires_grad);
          auto beta_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(beta, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(AddLayerNormV2, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x1_tensor, cast_x2_tensor, cast_gamma_tensor, cast_beta_tensor, cast_epsilon, cast_additionalOut] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x1_tensor, x2_tensor, gamma_tensor, beta_tensor, epsilon, additionalOut);

          // Run op
          (void)op->Call(cast_x1_tensor, cast_x2_tensor, cast_gamma_tensor, cast_beta_tensor, cast_epsilon, cast_additionalOut);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x1_tensor, cast_x2_tensor, cast_gamma_tensor, cast_beta_tensor, cast_epsilon, cast_additionalOut});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x1_tensor, cast_x2_tensor, cast_gamma_tensor, cast_beta_tensor, cast_epsilon, cast_additionalOut});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_AddLayerNormV2 end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_AddLayerNormV2 end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_AddLayerNormV2(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_AddLayerNormV2_Base(prim, args[1]);
}

class AddLayerNormV2PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AddLayerNormV2PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AddLayerNormV2PrimAdapter() = default;
   std::string name() override { return "AddLayerNormV2"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "AddLayerNormV2", false, true);
     return Pyboost_AddLayerNormV2_Base(prim::kPrimAddLayerNormV2, args);
   }
};


py::object Pyboost_Add_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Add start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAdd.signatures_;
    static Converter converter(&ops::gAdd);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Add start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Add, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Add end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Add end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Add(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Add_Base(prim, args[1]);
}

class AddPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AddPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AddPrimAdapter() = default;
   std::string name() override { return "Add"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Add", false, true);
     return Pyboost_Add_Base(prim::kPrimAdd, args);
   }
};


py::object Pyboost_Addmm_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Addmm start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAddmm.signatures_;
    static Converter converter(&ops::gAddmm);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto mat1 = converter.ToTensor(args, kIndex1);
    auto mat2 = converter.ToTensor(args, kIndex2);
    auto beta = converter.ToScalar(args, kIndex3);
    auto alpha = converter.ToScalar(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, mat1, mat2, beta, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Addmm start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto mat1_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mat1, true, op_run_info->requires_grad);
          auto mat2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mat2, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Addmm, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_mat1_tensor, cast_mat2_tensor, cast_beta, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, mat1_tensor, mat2_tensor, beta, alpha);

          // Run op
          (void)op->Call(cast_input_tensor, cast_mat1_tensor, cast_mat2_tensor, cast_beta, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_mat1_tensor, cast_mat2_tensor, cast_beta, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_mat1_tensor, cast_mat2_tensor, cast_beta, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Addmm end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Addmm end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Addmm(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Addmm_Base(prim, args[1]);
}

class AddmmPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AddmmPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AddmmPrimAdapter() = default;
   std::string name() override { return "Addmm"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Addmm", false, true);
     return Pyboost_Addmm_Base(prim::kPrimAddmm, args);
   }
};


py::object Pyboost_Arange_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Arange start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gArange.signatures_;
    static Converter converter(&ops::gArange);
    converter.Parse(args);
    auto start = converter.ToScalar(args, kIndex0);
    auto end = converter.ToScalar(args, kIndex1);
    auto step = converter.ToScalar(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [start, end, step, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Arange start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(Arange, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1, 2}};
          auto [cast_start, cast_end, cast_step, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, start, end, step, dtype);

          // Run op
          (void)op->Call(cast_start, cast_end, cast_step, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_start, cast_end, cast_step, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_start, cast_end, cast_step, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Arange end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Arange end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Arange(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Arange_Base(prim, args[1]);
}

class ArangePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ArangePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ArangePrimAdapter() = default;
   std::string name() override { return "Arange"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Arange", false, true);
     return Pyboost_Arange_Base(prim::kPrimArange, args);
   }
};


py::object Pyboost_ArgMaxExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ArgMaxExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gArgMaxExt.signatures_;
    static Converter converter(&ops::gArgMaxExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToIntOptional(args, kIndex1);
    auto keepdim = converter.ToBool(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, keepdim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ArgMaxExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ArgMaxExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_keepdim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, keepdim);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_keepdim);
          auto dim_value = PyNativeAlgo::PyBoost::OptionalToValue(dim);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, dim_value, cast_keepdim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, dim_value, cast_keepdim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ArgMaxExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ArgMaxExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ArgMaxExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ArgMaxExt_Base(prim, args[1]);
}

class ArgMaxExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ArgMaxExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ArgMaxExtPrimAdapter() = default;
   std::string name() override { return "ArgMaxExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ArgMaxExt", false, true);
     return Pyboost_ArgMaxExt_Base(prim::kPrimArgMaxExt, args);
   }
};


py::object Pyboost_ArgMaxWithValue_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ArgMaxWithValue start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gArgMaxWithValue.signatures_;
    static Converter converter(&ops::gArgMaxWithValue);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToInt(args, kIndex1);
    auto keep_dims = converter.ToBool(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis, keep_dims](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ArgMaxWithValue start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ArgMaxWithValue, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis, cast_keep_dims] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis, keep_dims);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis, cast_keep_dims);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_axis, cast_keep_dims});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_axis, cast_keep_dims});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ArgMaxWithValue end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ArgMaxWithValue end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ArgMaxWithValue(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ArgMaxWithValue_Base(prim, args[1]);
}

class ArgMaxWithValuePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ArgMaxWithValuePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ArgMaxWithValuePrimAdapter() = default;
   std::string name() override { return "ArgMaxWithValue"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ArgMaxWithValue", false, true);
     return Pyboost_ArgMaxWithValue_Base(prim::kPrimArgMaxWithValue, args);
   }
};


py::object Pyboost_ArgMinWithValue_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ArgMinWithValue start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gArgMinWithValue.signatures_;
    static Converter converter(&ops::gArgMinWithValue);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToInt(args, kIndex1);
    auto keep_dims = converter.ToBool(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis, keep_dims](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ArgMinWithValue start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ArgMinWithValue, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis, cast_keep_dims] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis, keep_dims);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis, cast_keep_dims);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_axis, cast_keep_dims});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_axis, cast_keep_dims});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ArgMinWithValue end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ArgMinWithValue end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ArgMinWithValue(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ArgMinWithValue_Base(prim, args[1]);
}

class ArgMinWithValuePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ArgMinWithValuePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ArgMinWithValuePrimAdapter() = default;
   std::string name() override { return "ArgMinWithValue"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ArgMinWithValue", false, true);
     return Pyboost_ArgMinWithValue_Base(prim::kPrimArgMinWithValue, args);
   }
};


py::object Pyboost_Atan2Ext_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Atan2Ext start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAtan2Ext.signatures_;
    static Converter converter(&ops::gAtan2Ext);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Atan2Ext start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Atan2Ext, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Atan2Ext end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Atan2Ext end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Atan2Ext(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Atan2Ext_Base(prim, args[1]);
}

class Atan2ExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   Atan2ExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~Atan2ExtPrimAdapter() = default;
   std::string name() override { return "Atan2Ext"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Atan2Ext", false, true);
     return Pyboost_Atan2Ext_Base(prim::kPrimAtan2Ext, args);
   }
};


py::object Pyboost_AvgPool2DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_AvgPool2DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAvgPool2DGrad.signatures_;
    static Converter converter(&ops::gAvgPool2DGrad);
    converter.Parse(args);
    auto grad = converter.ToTensor(args, kIndex0);
    auto image = converter.ToTensor(args, kIndex1);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex2);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex3);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex4);
    auto ceil_mode = converter.ToBool(args, kIndex5);
    auto count_include_pad = converter.ToBool(args, kIndex6);
    auto divisor_override = converter.ToIntOptional(args, kIndex7);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad, image, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_AvgPool2DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad, true, op_run_info->requires_grad);
          auto image_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(image, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(AvgPool2DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_tensor, cast_image_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, cast_divisor_override] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_tensor, image_tensor, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);

          // Run op
          (void)op->Call(cast_grad_tensor, cast_image_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, cast_divisor_override);
          auto divisor_override_value = PyNativeAlgo::PyBoost::OptionalToValue(divisor_override);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_tensor, cast_image_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, divisor_override_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_tensor, cast_image_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, divisor_override_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_AvgPool2DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_AvgPool2DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_AvgPool2DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_AvgPool2DGrad_Base(prim, args[1]);
}

class AvgPool2DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AvgPool2DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AvgPool2DGradPrimAdapter() = default;
   std::string name() override { return "AvgPool2DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "AvgPool2DGrad", false, true);
     return Pyboost_AvgPool2DGrad_Base(prim::kPrimAvgPool2DGrad, args);
   }
};


py::object Pyboost_AvgPool2D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_AvgPool2D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gAvgPool2D.signatures_;
    static Converter converter(&ops::gAvgPool2D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex2);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex3);
    auto ceil_mode = converter.ToBool(args, kIndex4);
    auto count_include_pad = converter.ToBool(args, kIndex5);
    auto divisor_override = converter.ToIntOptional(args, kIndex6);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_AvgPool2D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(AvgPool2D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, cast_divisor_override] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);

          // Run op
          (void)op->Call(cast_input_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, cast_divisor_override);
          auto divisor_override_value = PyNativeAlgo::PyBoost::OptionalToValue(divisor_override);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, divisor_override_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_kernel_size, cast_stride, cast_padding, cast_ceil_mode, cast_count_include_pad, divisor_override_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_AvgPool2D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_AvgPool2D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_AvgPool2D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_AvgPool2D_Base(prim, args[1]);
}

class AvgPool2DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   AvgPool2DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~AvgPool2DPrimAdapter() = default;
   std::string name() override { return "AvgPool2D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "AvgPool2D", false, true);
     return Pyboost_AvgPool2D_Base(prim::kPrimAvgPool2D, args);
   }
};


py::object Pyboost_BatchMatMul_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BatchMatMul start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBatchMatMul.signatures_;
    static Converter converter(&ops::gBatchMatMul);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto y = converter.ToTensor(args, kIndex1);
    auto transpose_a = converter.ToBool(args, kIndex2);
    auto transpose_b = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, y, transpose_a, transpose_b](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchMatMul start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BatchMatMul, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_y_tensor, cast_transpose_a, cast_transpose_b] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, y_tensor, transpose_a, transpose_b);

          // Run op
          (void)op->Call(cast_x_tensor, cast_y_tensor, cast_transpose_a, cast_transpose_b);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_y_tensor, cast_transpose_a, cast_transpose_b});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_y_tensor, cast_transpose_a, cast_transpose_b});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchMatMul end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BatchMatMul end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BatchMatMul(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BatchMatMul_Base(prim, args[1]);
}

class BatchMatMulPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BatchMatMulPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BatchMatMulPrimAdapter() = default;
   std::string name() override { return "BatchMatMul"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BatchMatMul", false, true);
     return Pyboost_BatchMatMul_Base(prim::kPrimBatchMatMul, args);
   }
};


py::object Pyboost_BatchNormExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BatchNormExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBatchNormExt.signatures_;
    static Converter converter(&ops::gBatchNormExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto weight = converter.ToTensor(args, kIndex1);
    auto bias = converter.ToTensor(args, kIndex2);
    auto running_mean = converter.ToTensor(args, kIndex3);
    auto runnning_var = converter.ToTensor(args, kIndex4);
    auto training = converter.ToBool(args, kIndex5);
    auto momentum = converter.ToFloat(args, kIndex6);
    auto epsilon = converter.ToFloat(args, kIndex7);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, weight, bias, running_mean, runnning_var, training, momentum, epsilon](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchNormExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto bias_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);
          auto running_mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(running_mean, true, op_run_info->requires_grad);
          auto runnning_var_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(runnning_var, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BatchNormExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_weight_tensor, cast_bias_tensor, cast_running_mean_tensor, cast_runnning_var_tensor, cast_training, cast_momentum, cast_epsilon] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, weight_tensor, bias_tensor, running_mean_tensor, runnning_var_tensor, training, momentum, epsilon);

          // Run op
          (void)op->Call(cast_input_tensor, cast_weight_tensor, cast_bias_tensor, cast_running_mean_tensor, cast_runnning_var_tensor, cast_training, cast_momentum, cast_epsilon);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_weight_tensor, cast_bias_tensor, cast_running_mean_tensor, cast_runnning_var_tensor, cast_training, cast_momentum, cast_epsilon});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_weight_tensor, cast_bias_tensor, cast_running_mean_tensor, cast_runnning_var_tensor, cast_training, cast_momentum, cast_epsilon});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchNormExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BatchNormExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BatchNormExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BatchNormExt_Base(prim, args[1]);
}

class BatchNormExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BatchNormExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BatchNormExtPrimAdapter() = default;
   std::string name() override { return "BatchNormExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BatchNormExt", false, true);
     return Pyboost_BatchNormExt_Base(prim::kPrimBatchNormExt, args);
   }
};


py::object Pyboost_BatchNormGradExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BatchNormGradExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBatchNormGradExt.signatures_;
    static Converter converter(&ops::gBatchNormGradExt);
    converter.Parse(args);
    auto dout = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto weight = converter.ToTensor(args, kIndex2);
    auto running_mean = converter.ToTensor(args, kIndex3);
    auto running_var = converter.ToTensor(args, kIndex4);
    auto saved_mean = converter.ToTensor(args, kIndex5);
    auto saved_rstd = converter.ToTensor(args, kIndex6);
    auto training = converter.ToBool(args, kIndex7);
    auto eps = converter.ToFloat(args, kIndex8);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dout, input, weight, running_mean, running_var, saved_mean, saved_rstd, training, eps](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchNormGradExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto running_mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(running_mean, true, op_run_info->requires_grad);
          auto running_var_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(running_var, true, op_run_info->requires_grad);
          auto saved_mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(saved_mean, true, op_run_info->requires_grad);
          auto saved_rstd_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(saved_rstd, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BatchNormGradExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dout_tensor, cast_input_tensor, cast_weight_tensor, cast_running_mean_tensor, cast_running_var_tensor, cast_saved_mean_tensor, cast_saved_rstd_tensor, cast_training, cast_eps] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dout_tensor, input_tensor, weight_tensor, running_mean_tensor, running_var_tensor, saved_mean_tensor, saved_rstd_tensor, training, eps);

          // Run op
          (void)op->Call(cast_dout_tensor, cast_input_tensor, cast_weight_tensor, cast_running_mean_tensor, cast_running_var_tensor, cast_saved_mean_tensor, cast_saved_rstd_tensor, cast_training, cast_eps);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dout_tensor, cast_input_tensor, cast_weight_tensor, cast_running_mean_tensor, cast_running_var_tensor, cast_saved_mean_tensor, cast_saved_rstd_tensor, cast_training, cast_eps});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dout_tensor, cast_input_tensor, cast_weight_tensor, cast_running_mean_tensor, cast_running_var_tensor, cast_saved_mean_tensor, cast_saved_rstd_tensor, cast_training, cast_eps});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchNormGradExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BatchNormGradExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BatchNormGradExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BatchNormGradExt_Base(prim, args[1]);
}

class BatchNormGradExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BatchNormGradExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BatchNormGradExtPrimAdapter() = default;
   std::string name() override { return "BatchNormGradExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BatchNormGradExt", false, true);
     return Pyboost_BatchNormGradExt_Base(prim::kPrimBatchNormGradExt, args);
   }
};


py::object Pyboost_BinaryCrossEntropyGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BinaryCrossEntropyGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBinaryCrossEntropyGrad.signatures_;
    static Converter converter(&ops::gBinaryCrossEntropyGrad);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto target = converter.ToTensor(args, kIndex1);
    auto grad_output = converter.ToTensor(args, kIndex2);
    auto weight = converter.ToTensorOptional(args, kIndex3);
    auto reduction = converter.ToInt(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, target, grad_output, weight, reduction](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BinaryCrossEntropyGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto target_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(target, true, op_run_info->requires_grad);
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto weight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BinaryCrossEntropyGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_target_tensor, cast_grad_output_tensor, cast_weight_optional, cast_reduction] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, target_tensor, grad_output_tensor, weight_optional, reduction);

          // Run op
          (void)op->Call(cast_input_tensor, cast_target_tensor, cast_grad_output_tensor, cast_weight_optional, cast_reduction);
          auto weight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_weight_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_target_tensor, cast_grad_output_tensor, weight_value, cast_reduction});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_target_tensor, cast_grad_output_tensor, weight_value, cast_reduction});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BinaryCrossEntropyGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BinaryCrossEntropyGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BinaryCrossEntropyGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BinaryCrossEntropyGrad_Base(prim, args[1]);
}

class BinaryCrossEntropyGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BinaryCrossEntropyGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BinaryCrossEntropyGradPrimAdapter() = default;
   std::string name() override { return "BinaryCrossEntropyGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BinaryCrossEntropyGrad", false, true);
     return Pyboost_BinaryCrossEntropyGrad_Base(prim::kPrimBinaryCrossEntropyGrad, args);
   }
};


py::object Pyboost_BinaryCrossEntropy_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BinaryCrossEntropy start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBinaryCrossEntropy.signatures_;
    static Converter converter(&ops::gBinaryCrossEntropy);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto target = converter.ToTensor(args, kIndex1);
    auto weight = converter.ToTensorOptional(args, kIndex2);
    auto reduction = converter.ToInt(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, target, weight, reduction](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BinaryCrossEntropy start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto target_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(target, true, op_run_info->requires_grad);
          auto weight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BinaryCrossEntropy, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_target_tensor, cast_weight_optional, cast_reduction] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, target_tensor, weight_optional, reduction);

          // Run op
          (void)op->Call(cast_input_tensor, cast_target_tensor, cast_weight_optional, cast_reduction);
          auto weight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_weight_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_target_tensor, weight_value, cast_reduction});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_target_tensor, weight_value, cast_reduction});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BinaryCrossEntropy end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BinaryCrossEntropy end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BinaryCrossEntropy(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BinaryCrossEntropy_Base(prim, args[1]);
}

class BinaryCrossEntropyPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BinaryCrossEntropyPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BinaryCrossEntropyPrimAdapter() = default;
   std::string name() override { return "BinaryCrossEntropy"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BinaryCrossEntropy", false, true);
     return Pyboost_BinaryCrossEntropy_Base(prim::kPrimBinaryCrossEntropy, args);
   }
};


py::object Pyboost_BinaryCrossEntropyWithLogitsBackward_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BinaryCrossEntropyWithLogitsBackward start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBinaryCrossEntropyWithLogitsBackward.signatures_;
    static Converter converter(&ops::gBinaryCrossEntropyWithLogitsBackward);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto target = converter.ToTensor(args, kIndex2);
    auto weight = converter.ToTensorOptional(args, kIndex3);
    auto posWeight = converter.ToTensorOptional(args, kIndex4);
    auto reduction = converter.ToInt(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, target, weight, posWeight, reduction](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BinaryCrossEntropyWithLogitsBackward start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto target_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(target, true, op_run_info->requires_grad);
          auto weight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto posWeight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(posWeight, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BinaryCrossEntropyWithLogitsBackward, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_target_tensor, cast_weight_optional, cast_posWeight_optional, cast_reduction] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, target_tensor, weight_optional, posWeight_optional, reduction);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_target_tensor, cast_weight_optional, cast_posWeight_optional, cast_reduction);
          auto weight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_weight_optional);
          auto posWeight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_posWeight_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_target_tensor, weight_value, posWeight_value, cast_reduction});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_target_tensor, weight_value, posWeight_value, cast_reduction});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BinaryCrossEntropyWithLogitsBackward end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BinaryCrossEntropyWithLogitsBackward end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BinaryCrossEntropyWithLogitsBackward(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BinaryCrossEntropyWithLogitsBackward_Base(prim, args[1]);
}

class BinaryCrossEntropyWithLogitsBackwardPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BinaryCrossEntropyWithLogitsBackwardPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BinaryCrossEntropyWithLogitsBackwardPrimAdapter() = default;
   std::string name() override { return "BinaryCrossEntropyWithLogitsBackward"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BinaryCrossEntropyWithLogitsBackward", false, true);
     return Pyboost_BinaryCrossEntropyWithLogitsBackward_Base(prim::kPrimBinaryCrossEntropyWithLogitsBackward, args);
   }
};


py::object Pyboost_BCEWithLogitsLoss_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BCEWithLogitsLoss start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBCEWithLogitsLoss.signatures_;
    static Converter converter(&ops::gBCEWithLogitsLoss);
    converter.Parse(args);
    auto logits = converter.ToTensor(args, kIndex0);
    auto label = converter.ToTensor(args, kIndex1);
    auto weight = converter.ToTensorOptional(args, kIndex2);
    auto posWeight = converter.ToTensorOptional(args, kIndex3);
    auto reduction = converter.ToInt(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [logits, label, weight, posWeight, reduction](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BCEWithLogitsLoss start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto logits_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(logits, true, op_run_info->requires_grad);
          auto label_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(label, true, op_run_info->requires_grad);
          auto weight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto posWeight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(posWeight, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BCEWithLogitsLoss, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_logits_tensor, cast_label_tensor, cast_weight_optional, cast_posWeight_optional, cast_reduction] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, logits_tensor, label_tensor, weight_optional, posWeight_optional, reduction);

          // Run op
          (void)op->Call(cast_logits_tensor, cast_label_tensor, cast_weight_optional, cast_posWeight_optional, cast_reduction);
          auto weight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_weight_optional);
          auto posWeight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_posWeight_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_logits_tensor, cast_label_tensor, weight_value, posWeight_value, cast_reduction});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_logits_tensor, cast_label_tensor, weight_value, posWeight_value, cast_reduction});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BCEWithLogitsLoss end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BCEWithLogitsLoss end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BCEWithLogitsLoss(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BCEWithLogitsLoss_Base(prim, args[1]);
}

class BCEWithLogitsLossPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BCEWithLogitsLossPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BCEWithLogitsLossPrimAdapter() = default;
   std::string name() override { return "BCEWithLogitsLoss"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BCEWithLogitsLoss", false, true);
     return Pyboost_BCEWithLogitsLoss_Base(prim::kPrimBCEWithLogitsLoss, args);
   }
};


py::object Pyboost_BatchMatMulExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BatchMatMulExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBatchMatMulExt.signatures_;
    static Converter converter(&ops::gBatchMatMulExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto mat2 = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, mat2](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchMatMulExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto mat2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mat2, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BatchMatMulExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_mat2_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, mat2_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_mat2_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_mat2_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_mat2_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BatchMatMulExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BatchMatMulExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BatchMatMulExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BatchMatMulExt_Base(prim, args[1]);
}

class BatchMatMulExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BatchMatMulExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BatchMatMulExtPrimAdapter() = default;
   std::string name() override { return "BatchMatMulExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BatchMatMulExt", false, true);
     return Pyboost_BatchMatMulExt_Base(prim::kPrimBatchMatMulExt, args);
   }
};


py::object Pyboost_BroadcastTo_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_BroadcastTo start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gBroadcastTo.signatures_;
    static Converter converter(&ops::gBroadcastTo);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto shape = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, shape](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_BroadcastTo start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(BroadcastTo, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_shape] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, shape);

          // Run op
          (void)op->Call(cast_input_tensor, cast_shape);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_shape});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_shape});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_BroadcastTo end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_BroadcastTo end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_BroadcastTo(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_BroadcastTo_Base(prim, args[1]);
}

class BroadcastToPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   BroadcastToPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~BroadcastToPrimAdapter() = default;
   std::string name() override { return "BroadcastTo"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "BroadcastTo", false, true);
     return Pyboost_BroadcastTo_Base(prim::kPrimBroadcastTo, args);
   }
};


py::object Pyboost_Cast_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Cast start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCast.signatures_;
    static Converter converter(&ops::gCast);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto dtype = converter.ToDtype(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Cast start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Cast, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, dtype);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_dtype);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_dtype});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_dtype});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Cast end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Cast end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Cast(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Cast_Base(prim, args[1]);
}

class CastPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   CastPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~CastPrimAdapter() = default;
   std::string name() override { return "Cast"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Cast", false, true);
     return Pyboost_Cast_Base(prim::kPrimCast, args);
   }
};


py::object Pyboost_Ceil_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Ceil start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCeil.signatures_;
    static Converter converter(&ops::gCeil);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Ceil start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Ceil, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Ceil end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Ceil end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Ceil(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Ceil_Base(prim, args[1]);
}

class CeilPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   CeilPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~CeilPrimAdapter() = default;
   std::string name() override { return "Ceil"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Ceil", false, true);
     return Pyboost_Ceil_Base(prim::kPrimCeil, args);
   }
};


py::object Pyboost_Chunk_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Chunk start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gChunk.signatures_;
    static Converter converter(&ops::gChunk);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto chunks = converter.ToInt(args, kIndex1);
    auto dim = converter.ToInt(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, chunks, dim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Chunk start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Chunk, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_chunks, cast_dim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, chunks, dim);

          // Run op
          (void)op->Call(cast_input_tensor, cast_chunks, cast_dim);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_chunks, cast_dim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_chunks, cast_dim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Chunk end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Chunk end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Chunk(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Chunk_Base(prim, args[1]);
}

class ChunkPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ChunkPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ChunkPrimAdapter() = default;
   std::string name() override { return "Chunk"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Chunk", false, true);
     return Pyboost_Chunk_Base(prim::kPrimChunk, args);
   }
};


py::object Pyboost_ClampScalar_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ClampScalar start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gClampScalar.signatures_;
    static Converter converter(&ops::gClampScalar);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto min = converter.ToScalarOptional(args, kIndex1);
    auto max = converter.ToScalarOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, min, max](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ClampScalar start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ClampScalar, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_min, cast_max] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, min, max);

          // Run op
          (void)op->Call(cast_input_tensor, cast_min, cast_max);
          auto min_value = PyNativeAlgo::PyBoost::OptionalToValue(min);
          auto max_value = PyNativeAlgo::PyBoost::OptionalToValue(max);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, min_value, max_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, min_value, max_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ClampScalar end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ClampScalar end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ClampScalar(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ClampScalar_Base(prim, args[1]);
}

class ClampScalarPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ClampScalarPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ClampScalarPrimAdapter() = default;
   std::string name() override { return "ClampScalar"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ClampScalar", false, true);
     return Pyboost_ClampScalar_Base(prim::kPrimClampScalar, args);
   }
};


py::object Pyboost_ClampTensor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ClampTensor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gClampTensor.signatures_;
    static Converter converter(&ops::gClampTensor);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto min = converter.ToTensorOptional(args, kIndex1);
    auto max = converter.ToTensorOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, min, max](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ClampTensor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto min_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(min, true, op_run_info->requires_grad);
          auto max_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(max, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ClampTensor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_min_optional, cast_max_optional] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, min_optional, max_optional);

          // Run op
          (void)op->Call(cast_input_tensor, cast_min_optional, cast_max_optional);
          auto min_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_min_optional);
          auto max_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_max_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, min_value, max_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, min_value, max_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ClampTensor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ClampTensor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ClampTensor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ClampTensor_Base(prim, args[1]);
}

class ClampTensorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ClampTensorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ClampTensorPrimAdapter() = default;
   std::string name() override { return "ClampTensor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ClampTensor", false, true);
     return Pyboost_ClampTensor_Base(prim::kPrimClampTensor, args);
   }
};


py::object Pyboost_Col2ImExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Col2ImExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCol2ImExt.signatures_;
    static Converter converter(&ops::gCol2ImExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex2);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex3);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex4);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, output_size, kernel_size, dilation, padding, stride](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Col2ImExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Col2ImExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_output_size, cast_kernel_size, cast_dilation, cast_padding, cast_stride] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, output_size, kernel_size, dilation, padding, stride);

          // Run op
          (void)op->Call(cast_input_tensor, cast_output_size, cast_kernel_size, cast_dilation, cast_padding, cast_stride);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_output_size, cast_kernel_size, cast_dilation, cast_padding, cast_stride});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_output_size, cast_kernel_size, cast_dilation, cast_padding, cast_stride});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Col2ImExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Col2ImExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Col2ImExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Col2ImExt_Base(prim, args[1]);
}

class Col2ImExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   Col2ImExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~Col2ImExtPrimAdapter() = default;
   std::string name() override { return "Col2ImExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Col2ImExt", false, true);
     return Pyboost_Col2ImExt_Base(prim::kPrimCol2ImExt, args);
   }
};


py::object Pyboost_Col2ImGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Col2ImGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCol2ImGrad.signatures_;
    static Converter converter(&ops::gCol2ImGrad);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex2);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex3);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, kernel_size, dilation, padding, stride](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Col2ImGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Col2ImGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, kernel_size, dilation, padding, stride);

          // Run op
          (void)op->Call(cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Col2ImGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Col2ImGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Col2ImGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Col2ImGrad_Base(prim, args[1]);
}

class Col2ImGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   Col2ImGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~Col2ImGradPrimAdapter() = default;
   std::string name() override { return "Col2ImGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Col2ImGrad", false, true);
     return Pyboost_Col2ImGrad_Base(prim::kPrimCol2ImGrad, args);
   }
};


py::object Pyboost_Concat_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Concat start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gConcat.signatures_;
    static Converter converter(&ops::gConcat);
    converter.Parse(args);
    auto tensors = converter.ToTensorList<py::tuple>(args, kIndex0);
    auto axis = converter.ToInt(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [tensors, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Concat start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto tensors_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(tensors, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Concat, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_tensors_tensor_list, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensors_tensor_list, axis);

          // Run op
          (void)op->Call(cast_tensors_tensor_list, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensors_tensor_list, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensors_tensor_list, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Concat end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Concat end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Concat(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Concat_Base(prim, args[1]);
}

class ConcatPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ConcatPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ConcatPrimAdapter() = default;
   std::string name() override { return "Concat"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Concat", false, true);
     return Pyboost_Concat_Base(prim::kPrimConcat, args);
   }
};


py::object Pyboost_ConstantPadND_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ConstantPadND start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gConstantPadND.signatures_;
    static Converter converter(&ops::gConstantPadND);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);
    auto value = converter.ToScalar(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding, value](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ConstantPadND start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ConstantPadND, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding, cast_value] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding, value);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding, cast_value);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding, cast_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding, cast_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ConstantPadND end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ConstantPadND end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ConstantPadND(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ConstantPadND_Base(prim, args[1]);
}

class ConstantPadNDPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ConstantPadNDPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ConstantPadNDPrimAdapter() = default;
   std::string name() override { return "ConstantPadND"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ConstantPadND", false, true);
     return Pyboost_ConstantPadND_Base(prim::kPrimConstantPadND, args);
   }
};


py::object Pyboost_Contiguous_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Contiguous start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gContiguous.signatures_;
    static Converter converter(&ops::gContiguous);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Contiguous start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Contiguous, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Contiguous end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Contiguous end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Contiguous(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Contiguous_Base(prim, args[1]);
}

class ContiguousPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ContiguousPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ContiguousPrimAdapter() = default;
   std::string name() override { return "Contiguous"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Contiguous", false, true);
     return Pyboost_Contiguous_Base(prim::kPrimContiguous, args);
   }
};


py::object Pyboost_ConvolutionGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ConvolutionGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gConvolutionGrad.signatures_;
    static Converter converter(&ops::gConvolutionGrad);
    converter.Parse(args);
    auto dout = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto weight = converter.ToTensor(args, kIndex2);
    auto bias = converter.ToTensorOptional(args, kIndex3);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex4);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex5);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex6);
    auto transposed = converter.ToBool(args, kIndex7);
    auto output_padding = converter.ToIntList<py::tuple>(args, kIndex8);
    auto groups = converter.ToInt(args, kIndex9);
    auto output_mask = converter.ToIntList<py::tuple>(args, kIndex10);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dout, input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, output_mask](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ConvolutionGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ConvolutionGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dout_tensor, cast_input_tensor, cast_weight_tensor, cast_bias_optional, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups, cast_output_mask] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dout_tensor, input_tensor, weight_tensor, bias_optional, stride, padding, dilation, transposed, output_padding, groups, output_mask);

          // Run op
          (void)op->Call(cast_dout_tensor, cast_input_tensor, cast_weight_tensor, cast_bias_optional, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups, cast_output_mask);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dout_tensor, cast_input_tensor, cast_weight_tensor, bias_value, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups, cast_output_mask});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dout_tensor, cast_input_tensor, cast_weight_tensor, bias_value, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups, cast_output_mask});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ConvolutionGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ConvolutionGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ConvolutionGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ConvolutionGrad_Base(prim, args[1]);
}

class ConvolutionGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ConvolutionGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ConvolutionGradPrimAdapter() = default;
   std::string name() override { return "ConvolutionGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ConvolutionGrad", false, true);
     return Pyboost_ConvolutionGrad_Base(prim::kPrimConvolutionGrad, args);
   }
};


py::object Pyboost_Convolution_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Convolution start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gConvolution.signatures_;
    static Converter converter(&ops::gConvolution);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto weight = converter.ToTensor(args, kIndex1);
    auto bias = converter.ToTensorOptional(args, kIndex2);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex3);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex4);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex5);
    auto transposed = converter.ToBool(args, kIndex6);
    auto output_padding = converter.ToIntList<py::tuple>(args, kIndex7);
    auto groups = converter.ToInt(args, kIndex8);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, weight, bias, stride, padding, dilation, transposed, output_padding, groups](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Convolution start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Convolution, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_weight_tensor, cast_bias_optional, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, weight_tensor, bias_optional, stride, padding, dilation, transposed, output_padding, groups);

          // Run op
          (void)op->Call(cast_input_tensor, cast_weight_tensor, cast_bias_optional, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_weight_tensor, bias_value, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_weight_tensor, bias_value, cast_stride, cast_padding, cast_dilation, cast_transposed, cast_output_padding, cast_groups});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Convolution end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Convolution end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Convolution(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Convolution_Base(prim, args[1]);
}

class ConvolutionPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ConvolutionPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ConvolutionPrimAdapter() = default;
   std::string name() override { return "Convolution"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Convolution", false, true);
     return Pyboost_Convolution_Base(prim::kPrimConvolution, args);
   }
};


py::object Pyboost_Copy_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Copy start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCopy.signatures_;
    static Converter converter(&ops::gCopy);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Copy start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Copy, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Copy end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Copy end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Copy(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Copy_Base(prim, args[1]);
}

class CopyPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   CopyPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~CopyPrimAdapter() = default;
   std::string name() override { return "Copy"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Copy", false, true);
     return Pyboost_Copy_Base(prim::kPrimCopy, args);
   }
};


py::object Pyboost_Cos_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Cos start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCos.signatures_;
    static Converter converter(&ops::gCos);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Cos start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Cos, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Cos end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Cos end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Cos(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Cos_Base(prim, args[1]);
}

class CosPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   CosPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~CosPrimAdapter() = default;
   std::string name() override { return "Cos"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Cos", false, true);
     return Pyboost_Cos_Base(prim::kPrimCos, args);
   }
};


py::object Pyboost_CumsumExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_CumsumExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gCumsumExt.signatures_;
    static Converter converter(&ops::gCumsumExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto dtype = converter.ToDtypeOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_CumsumExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(CumsumExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, dtype);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dim, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dim, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_CumsumExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_CumsumExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_CumsumExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_CumsumExt_Base(prim, args[1]);
}

class CumsumExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   CumsumExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~CumsumExtPrimAdapter() = default;
   std::string name() override { return "CumsumExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "CumsumExt", false, true);
     return Pyboost_CumsumExt_Base(prim::kPrimCumsumExt, args);
   }
};


py::object Pyboost_Dense_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Dense start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDense.signatures_;
    static Converter converter(&ops::gDense);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto weight = converter.ToTensor(args, kIndex1);
    auto bias = converter.ToTensorOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, weight, bias](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Dense start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Dense, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_weight_tensor, cast_bias_optional] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, weight_tensor, bias_optional);

          // Run op
          (void)op->Call(cast_input_tensor, cast_weight_tensor, cast_bias_optional);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_weight_tensor, bias_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_weight_tensor, bias_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Dense end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Dense end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Dense(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Dense_Base(prim, args[1]);
}

class DensePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DensePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DensePrimAdapter() = default;
   std::string name() override { return "Dense"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Dense", false, true);
     return Pyboost_Dense_Base(prim::kPrimDense, args);
   }
};


py::object Pyboost_Div_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Div start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDiv.signatures_;
    static Converter converter(&ops::gDiv);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto y = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, y](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Div start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Div, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_x_tensor, cast_y_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, x_tensor, y_tensor);

          // Run op
          (void)op->Call(cast_x_tensor, cast_y_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_y_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_y_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Div end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Div end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Div(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Div_Base(prim, args[1]);
}

class DivPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DivPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DivPrimAdapter() = default;
   std::string name() override { return "Div"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Div", false, true);
     return Pyboost_Div_Base(prim::kPrimDiv, args);
   }
};


py::object Pyboost_DivMod_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_DivMod start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDivMod.signatures_;
    static Converter converter(&ops::gDivMod);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto y = converter.ToTensor(args, kIndex1);
    auto rounding_mode = converter.ToIntOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, y, rounding_mode](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_DivMod start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(DivMod, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}, {2}};
          auto [cast_x_tensor, cast_y_tensor, cast_rounding_mode] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<2>(op_run_info, same_type_table, x_tensor, y_tensor, rounding_mode);

          // Run op
          (void)op->Call(cast_x_tensor, cast_y_tensor, cast_rounding_mode);
          auto rounding_mode_value = PyNativeAlgo::PyBoost::OptionalToValue(rounding_mode);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_y_tensor, rounding_mode_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_y_tensor, rounding_mode_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_DivMod end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_DivMod end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_DivMod(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_DivMod_Base(prim, args[1]);
}

class DivModPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DivModPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DivModPrimAdapter() = default;
   std::string name() override { return "DivMod"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "DivMod", false, true);
     return Pyboost_DivMod_Base(prim::kPrimDivMod, args);
   }
};


py::object Pyboost_Dot_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Dot start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDot.signatures_;
    static Converter converter(&ops::gDot);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Dot start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Dot, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Dot end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Dot end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Dot(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Dot_Base(prim, args[1]);
}

class DotPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DotPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DotPrimAdapter() = default;
   std::string name() override { return "Dot"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Dot", false, true);
     return Pyboost_Dot_Base(prim::kPrimDot, args);
   }
};


py::object Pyboost_DropoutDoMaskExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_DropoutDoMaskExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDropoutDoMaskExt.signatures_;
    static Converter converter(&ops::gDropoutDoMaskExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto mask = converter.ToTensor(args, kIndex1);
    auto p = converter.ToFloat(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, mask, p](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutDoMaskExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto mask_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mask, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(DropoutDoMaskExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_mask_tensor, cast_p] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, mask_tensor, p);

          // Run op
          (void)op->Call(cast_input_tensor, cast_mask_tensor, cast_p);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_mask_tensor, cast_p});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_mask_tensor, cast_p});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutDoMaskExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_DropoutDoMaskExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_DropoutDoMaskExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_DropoutDoMaskExt_Base(prim, args[1]);
}

class DropoutDoMaskExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DropoutDoMaskExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DropoutDoMaskExtPrimAdapter() = default;
   std::string name() override { return "DropoutDoMaskExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "DropoutDoMaskExt", false, true);
     return Pyboost_DropoutDoMaskExt_Base(prim::kPrimDropoutDoMaskExt, args);
   }
};


py::object Pyboost_DropoutExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_DropoutExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDropoutExt.signatures_;
    static Converter converter(&ops::gDropoutExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto p = converter.ToFloat(args, kIndex1);
    auto seed = converter.ToTensor(args, kIndex2);
    auto offset = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, p, seed, offset](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(DropoutExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_p, cast_seed_tensor, cast_offset_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, p, seed_tensor, offset_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_p, cast_seed_tensor, cast_offset_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_p, cast_seed_tensor, cast_offset_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_p, cast_seed_tensor, cast_offset_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_DropoutExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_DropoutExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_DropoutExt_Base(prim, args[1]);
}

class DropoutExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DropoutExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DropoutExtPrimAdapter() = default;
   std::string name() override { return "DropoutExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "DropoutExt", false, true);
     return Pyboost_DropoutExt_Base(prim::kPrimDropoutExt, args);
   }
};


py::object Pyboost_DropoutGenMaskExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_DropoutGenMaskExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDropoutGenMaskExt.signatures_;
    static Converter converter(&ops::gDropoutGenMaskExt);
    converter.Parse(args);
    auto shape = converter.ToIntList<py::tuple>(args, kIndex0);
    auto p = converter.ToFloat(args, kIndex1);
    auto seed = converter.ToInt(args, kIndex2);
    auto offset = converter.ToInt(args, kIndex3);
    auto dtype = converter.ToDtype(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [shape, p, seed, offset, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutGenMaskExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(DropoutGenMaskExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_shape, cast_p, cast_seed, cast_offset, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, shape, p, seed, offset, dtype);

          // Run op
          (void)op->Call(cast_shape, cast_p, cast_seed, cast_offset, cast_dtype);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_shape, cast_p, cast_seed, cast_offset, cast_dtype});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_shape, cast_p, cast_seed, cast_offset, cast_dtype});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutGenMaskExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_DropoutGenMaskExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_DropoutGenMaskExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_DropoutGenMaskExt_Base(prim, args[1]);
}

class DropoutGenMaskExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DropoutGenMaskExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DropoutGenMaskExtPrimAdapter() = default;
   std::string name() override { return "DropoutGenMaskExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "DropoutGenMaskExt", false, true);
     return Pyboost_DropoutGenMaskExt_Base(prim::kPrimDropoutGenMaskExt, args);
   }
};


py::object Pyboost_DropoutGradExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_DropoutGradExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDropoutGradExt.signatures_;
    static Converter converter(&ops::gDropoutGradExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto mask = converter.ToTensor(args, kIndex1);
    auto p = converter.ToFloat(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, mask, p](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutGradExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto mask_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mask, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(DropoutGradExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_mask_tensor, cast_p] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, mask_tensor, p);

          // Run op
          (void)op->Call(cast_input_tensor, cast_mask_tensor, cast_p);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_mask_tensor, cast_p});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_mask_tensor, cast_p});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_DropoutGradExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_DropoutGradExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_DropoutGradExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_DropoutGradExt_Base(prim, args[1]);
}

class DropoutGradExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DropoutGradExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DropoutGradExtPrimAdapter() = default;
   std::string name() override { return "DropoutGradExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "DropoutGradExt", false, true);
     return Pyboost_DropoutGradExt_Base(prim::kPrimDropoutGradExt, args);
   }
};


py::object Pyboost_EluExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_EluExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gEluExt.signatures_;
    static Converter converter(&ops::gEluExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto alpha = converter.ToFloat(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_EluExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(EluExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, alpha);

          // Run op
          (void)op->Call(cast_input_tensor, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_EluExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_EluExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_EluExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_EluExt_Base(prim, args[1]);
}

class EluExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EluExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EluExtPrimAdapter() = default;
   std::string name() override { return "EluExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "EluExt", false, true);
     return Pyboost_EluExt_Base(prim::kPrimEluExt, args);
   }
};


py::object Pyboost_EluGradExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_EluGradExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gEluGradExt.signatures_;
    static Converter converter(&ops::gEluGradExt);
    converter.Parse(args);
    auto dout = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);
    auto alpha = converter.ToFloat(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dout, x, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_EluGradExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(EluGradExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dout_tensor, cast_x_tensor, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dout_tensor, x_tensor, alpha);

          // Run op
          (void)op->Call(cast_dout_tensor, cast_x_tensor, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dout_tensor, cast_x_tensor, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dout_tensor, cast_x_tensor, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_EluGradExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_EluGradExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_EluGradExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_EluGradExt_Base(prim, args[1]);
}

class EluGradExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EluGradExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EluGradExtPrimAdapter() = default;
   std::string name() override { return "EluGradExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "EluGradExt", false, true);
     return Pyboost_EluGradExt_Base(prim::kPrimEluGradExt, args);
   }
};


py::object Pyboost_Elu_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Elu start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gElu.signatures_;
    static Converter converter(&ops::gElu);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto alpha = converter.ToFloat(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Elu start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Elu, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, alpha);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Elu end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Elu end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Elu(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Elu_Base(prim, args[1]);
}

class EluPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EluPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EluPrimAdapter() = default;
   std::string name() override { return "Elu"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Elu", false, true);
     return Pyboost_Elu_Base(prim::kPrimElu, args);
   }
};


py::object Pyboost_EmbeddingDenseBackward_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_EmbeddingDenseBackward start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gEmbeddingDenseBackward.signatures_;
    static Converter converter(&ops::gEmbeddingDenseBackward);
    converter.Parse(args);
    auto grad = converter.ToTensor(args, kIndex0);
    auto indices = converter.ToTensor(args, kIndex1);
    auto num_weights = converter.ToInt(args, kIndex2);
    auto padding_idx = converter.ToIntOptional(args, kIndex3);
    auto scale_grad_by_freq = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad, indices, num_weights, padding_idx, scale_grad_by_freq](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_EmbeddingDenseBackward start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad, true, op_run_info->requires_grad);
          auto indices_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(indices, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(EmbeddingDenseBackward, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_tensor, cast_indices_tensor, cast_num_weights, cast_padding_idx, cast_scale_grad_by_freq] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_tensor, indices_tensor, num_weights, padding_idx, scale_grad_by_freq);

          // Run op
          (void)op->Call(cast_grad_tensor, cast_indices_tensor, cast_num_weights, cast_padding_idx, cast_scale_grad_by_freq);
          auto padding_idx_value = PyNativeAlgo::PyBoost::OptionalToValue(padding_idx);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_tensor, cast_indices_tensor, cast_num_weights, padding_idx_value, cast_scale_grad_by_freq});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_tensor, cast_indices_tensor, cast_num_weights, padding_idx_value, cast_scale_grad_by_freq});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_EmbeddingDenseBackward end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_EmbeddingDenseBackward end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_EmbeddingDenseBackward(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_EmbeddingDenseBackward_Base(prim, args[1]);
}

class EmbeddingDenseBackwardPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EmbeddingDenseBackwardPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EmbeddingDenseBackwardPrimAdapter() = default;
   std::string name() override { return "EmbeddingDenseBackward"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "EmbeddingDenseBackward", false, true);
     return Pyboost_EmbeddingDenseBackward_Base(prim::kPrimEmbeddingDenseBackward, args);
   }
};


py::object Pyboost_Embedding_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Embedding start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gEmbedding.signatures_;
    static Converter converter(&ops::gEmbedding);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto weight = converter.ToTensor(args, kIndex1);
    auto padding_idx = converter.ToIntOptional(args, kIndex2);
    auto max_norm = converter.ToFloatOptional(args, kIndex3);
    auto norm_type = converter.ToFloat(args, kIndex4);
    auto scale_grad_by_freq = converter.ToBool(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Embedding start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Embedding, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_weight_tensor, cast_padding_idx, cast_max_norm, cast_norm_type, cast_scale_grad_by_freq] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, weight_tensor, padding_idx, max_norm, norm_type, scale_grad_by_freq);

          // Run op
          (void)op->Call(cast_input_tensor, cast_weight_tensor, cast_padding_idx, cast_max_norm, cast_norm_type, cast_scale_grad_by_freq);
          auto padding_idx_value = PyNativeAlgo::PyBoost::OptionalToValue(padding_idx);
          auto max_norm_value = PyNativeAlgo::PyBoost::OptionalToValue(max_norm);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_weight_tensor, padding_idx_value, max_norm_value, cast_norm_type, cast_scale_grad_by_freq});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_weight_tensor, padding_idx_value, max_norm_value, cast_norm_type, cast_scale_grad_by_freq});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Embedding end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Embedding end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Embedding(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Embedding_Base(prim, args[1]);
}

class EmbeddingPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EmbeddingPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EmbeddingPrimAdapter() = default;
   std::string name() override { return "Embedding"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Embedding", false, true);
     return Pyboost_Embedding_Base(prim::kPrimEmbedding, args);
   }
};


py::object Pyboost_Equal_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Equal start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gEqual.signatures_;
    static Converter converter(&ops::gEqual);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Equal start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Equal, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Equal end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Equal end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Equal(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Equal_Base(prim, args[1]);
}

class EqualPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EqualPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EqualPrimAdapter() = default;
   std::string name() override { return "Equal"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Equal", false, true);
     return Pyboost_Equal_Base(prim::kPrimEqual, args);
   }
};


py::object Pyboost_Erf_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Erf start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gErf.signatures_;
    static Converter converter(&ops::gErf);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Erf start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Erf, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Erf end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Erf end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Erf(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Erf_Base(prim, args[1]);
}

class ErfPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ErfPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ErfPrimAdapter() = default;
   std::string name() override { return "Erf"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Erf", false, true);
     return Pyboost_Erf_Base(prim::kPrimErf, args);
   }
};


py::object Pyboost_Erfinv_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Erfinv start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gErfinv.signatures_;
    static Converter converter(&ops::gErfinv);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Erfinv start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Erfinv, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Erfinv end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Erfinv end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Erfinv(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Erfinv_Base(prim, args[1]);
}

class ErfinvPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ErfinvPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ErfinvPrimAdapter() = default;
   std::string name() override { return "Erfinv"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Erfinv", false, true);
     return Pyboost_Erfinv_Base(prim::kPrimErfinv, args);
   }
};


py::object Pyboost_Exp_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Exp start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gExp.signatures_;
    static Converter converter(&ops::gExp);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Exp start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Exp, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Exp end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Exp end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Exp(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Exp_Base(prim, args[1]);
}

class ExpPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ExpPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ExpPrimAdapter() = default;
   std::string name() override { return "Exp"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Exp", false, true);
     return Pyboost_Exp_Base(prim::kPrimExp, args);
   }
};


py::object Pyboost_ExpandDims_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ExpandDims start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gExpandDims.signatures_;
    static Converter converter(&ops::gExpandDims);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToInt(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ExpandDims start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ExpandDims, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, axis);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ExpandDims end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ExpandDims end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ExpandDims(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ExpandDims_Base(prim, args[1]);
}

class ExpandDimsPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ExpandDimsPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ExpandDimsPrimAdapter() = default;
   std::string name() override { return "ExpandDims"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ExpandDims", false, true);
     return Pyboost_ExpandDims_Base(prim::kPrimExpandDims, args);
   }
};


py::object Pyboost_Eye_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Eye start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gEye.signatures_;
    static Converter converter(&ops::gEye);
    converter.Parse(args);
    auto n = converter.ToInt(args, kIndex0);
    auto m = converter.ToInt(args, kIndex1);
    auto dtype = converter.ToDtype(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [n, m, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Eye start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(Eye, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_n, cast_m, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, n, m, dtype);

          // Run op
          (void)op->Call(cast_n, cast_m, cast_dtype);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_n, cast_m, cast_dtype});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_n, cast_m, cast_dtype});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Eye end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Eye end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Eye(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Eye_Base(prim, args[1]);
}

class EyePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   EyePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~EyePrimAdapter() = default;
   std::string name() override { return "Eye"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Eye", false, true);
     return Pyboost_Eye_Base(prim::kPrimEye, args);
   }
};


py::object Pyboost_FFNExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FFNExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFFNExt.signatures_;
    static Converter converter(&ops::gFFNExt);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto weight1 = converter.ToTensor(args, kIndex1);
    auto weight2 = converter.ToTensor(args, kIndex2);
    auto expertTokens = converter.ToIntListOptional<py::tuple>(args, kIndex3);
    auto bias1 = converter.ToTensorOptional(args, kIndex4);
    auto bias2 = converter.ToTensorOptional(args, kIndex5);
    auto scale = converter.ToTensorOptional(args, kIndex6);
    auto offset = converter.ToTensorOptional(args, kIndex7);
    auto deqScale1 = converter.ToTensorOptional(args, kIndex8);
    auto deqScale2 = converter.ToTensorOptional(args, kIndex9);
    auto antiquant_scale1 = converter.ToTensorOptional(args, kIndex10);
    auto antiquant_scale2 = converter.ToTensorOptional(args, kIndex11);
    auto antiquant_offset1 = converter.ToTensorOptional(args, kIndex12);
    auto antiquant_offset2 = converter.ToTensorOptional(args, kIndex13);
    auto activation = converter.ToInt(args, kIndex14);
    auto inner_precise = converter.ToInt(args, kIndex15);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, weight1, weight2, expertTokens, bias1, bias2, scale, offset, deqScale1, deqScale2, antiquant_scale1, antiquant_scale2, antiquant_offset1, antiquant_offset2, activation, inner_precise](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FFNExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto weight1_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight1, true, op_run_info->requires_grad);
          auto weight2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight2, true, op_run_info->requires_grad);
          auto bias1_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias1, true, op_run_info->requires_grad);
          auto bias2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias2, true, op_run_info->requires_grad);
          auto scale_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(scale, true, op_run_info->requires_grad);
          auto offset_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);
          auto deqScale1_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(deqScale1, true, op_run_info->requires_grad);
          auto deqScale2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(deqScale2, true, op_run_info->requires_grad);
          auto antiquant_scale1_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_scale1, true, op_run_info->requires_grad);
          auto antiquant_scale2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_scale2, true, op_run_info->requires_grad);
          auto antiquant_offset1_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_offset1, true, op_run_info->requires_grad);
          auto antiquant_offset2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_offset2, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(FFNExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_weight1_tensor, cast_weight2_tensor, cast_expertTokens, cast_bias1_optional, cast_bias2_optional, cast_scale_optional, cast_offset_optional, cast_deqScale1_optional, cast_deqScale2_optional, cast_antiquant_scale1_optional, cast_antiquant_scale2_optional, cast_antiquant_offset1_optional, cast_antiquant_offset2_optional, cast_activation, cast_inner_precise] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, weight1_tensor, weight2_tensor, expertTokens, bias1_optional, bias2_optional, scale_optional, offset_optional, deqScale1_optional, deqScale2_optional, antiquant_scale1_optional, antiquant_scale2_optional, antiquant_offset1_optional, antiquant_offset2_optional, activation, inner_precise);

          // Run op
          (void)op->Call(cast_x_tensor, cast_weight1_tensor, cast_weight2_tensor, cast_expertTokens, cast_bias1_optional, cast_bias2_optional, cast_scale_optional, cast_offset_optional, cast_deqScale1_optional, cast_deqScale2_optional, cast_antiquant_scale1_optional, cast_antiquant_scale2_optional, cast_antiquant_offset1_optional, cast_antiquant_offset2_optional, cast_activation, cast_inner_precise);
          auto expertTokens_value = PyNativeAlgo::PyBoost::OptionalToValue(expertTokens);
          auto bias1_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias1_optional);
          auto bias2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias2_optional);
          auto scale_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_scale_optional);
          auto offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_offset_optional);
          auto deqScale1_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_deqScale1_optional);
          auto deqScale2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_deqScale2_optional);
          auto antiquant_scale1_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_scale1_optional);
          auto antiquant_scale2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_scale2_optional);
          auto antiquant_offset1_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_offset1_optional);
          auto antiquant_offset2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_offset2_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_weight1_tensor, cast_weight2_tensor, expertTokens_value, bias1_value, bias2_value, scale_value, offset_value, deqScale1_value, deqScale2_value, antiquant_scale1_value, antiquant_scale2_value, antiquant_offset1_value, antiquant_offset2_value, cast_activation, cast_inner_precise});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_weight1_tensor, cast_weight2_tensor, expertTokens_value, bias1_value, bias2_value, scale_value, offset_value, deqScale1_value, deqScale2_value, antiquant_scale1_value, antiquant_scale2_value, antiquant_offset1_value, antiquant_offset2_value, cast_activation, cast_inner_precise});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FFNExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FFNExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FFNExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FFNExt_Base(prim, args[1]);
}

class FFNExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FFNExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FFNExtPrimAdapter() = default;
   std::string name() override { return "FFNExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FFNExt", false, true);
     return Pyboost_FFNExt_Base(prim::kPrimFFNExt, args);
   }
};


py::object Pyboost_FillScalar_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FillScalar start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFillScalar.signatures_;
    static Converter converter(&ops::gFillScalar);
    converter.Parse(args);
    auto size = converter.ToIntList<py::tuple>(args, kIndex0);
    auto fill_value = converter.ToScalar(args, kIndex1);
    auto dtype = converter.ToDtypeOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [size, fill_value, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FillScalar start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(FillScalar, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_size, cast_fill_value, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, size, fill_value, dtype);

          // Run op
          (void)op->Call(cast_size, cast_fill_value, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_size, cast_fill_value, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_size, cast_fill_value, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FillScalar end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FillScalar end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FillScalar(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FillScalar_Base(prim, args[1]);
}

class FillScalarPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FillScalarPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FillScalarPrimAdapter() = default;
   std::string name() override { return "FillScalar"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FillScalar", false, true);
     return Pyboost_FillScalar_Base(prim::kPrimFillScalar, args);
   }
};


py::object Pyboost_FillTensor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FillTensor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFillTensor.signatures_;
    static Converter converter(&ops::gFillTensor);
    converter.Parse(args);
    auto size = converter.ToIntList<py::tuple>(args, kIndex0);
    auto fill_value = converter.ToTensor(args, kIndex1);
    auto dtype = converter.ToDtypeOptional(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [size, fill_value, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FillTensor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto fill_value_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(fill_value, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(FillTensor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_size, cast_fill_value_tensor, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, size, fill_value_tensor, dtype);

          // Run op
          (void)op->Call(cast_size, cast_fill_value_tensor, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_size, cast_fill_value_tensor, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_size, cast_fill_value_tensor, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FillTensor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FillTensor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FillTensor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FillTensor_Base(prim, args[1]);
}

class FillTensorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FillTensorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FillTensorPrimAdapter() = default;
   std::string name() override { return "FillTensor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FillTensor", false, true);
     return Pyboost_FillTensor_Base(prim::kPrimFillTensor, args);
   }
};


py::object Pyboost_FlashAttentionScoreGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FlashAttentionScoreGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFlashAttentionScoreGrad.signatures_;
    static Converter converter(&ops::gFlashAttentionScoreGrad);
    converter.Parse(args);
    auto query = converter.ToTensor(args, kIndex0);
    auto key = converter.ToTensor(args, kIndex1);
    auto value = converter.ToTensor(args, kIndex2);
    auto dy = converter.ToTensor(args, kIndex3);
    auto pse_shift = converter.ToTensorOptional(args, kIndex4);
    auto drop_mask = converter.ToTensorOptional(args, kIndex5);
    auto padding_mask = converter.ToTensorOptional(args, kIndex6);
    auto atten_mask = converter.ToTensorOptional(args, kIndex7);
    auto softmax_max = converter.ToTensorOptional(args, kIndex8);
    auto softmax_sum = converter.ToTensorOptional(args, kIndex9);
    auto softmax_in = converter.ToTensorOptional(args, kIndex10);
    auto attention_in = converter.ToTensorOptional(args, kIndex11);
    auto prefix = converter.ToIntListOptional<py::tuple>(args, kIndex12);
    auto actual_seq_qlen = converter.ToIntListOptional<py::tuple>(args, kIndex13);
    auto actual_seq_kvlen = converter.ToIntListOptional<py::tuple>(args, kIndex14);
    auto head_num = converter.ToInt(args, kIndex15);
    auto keep_prob = converter.ToFloat(args, kIndex16);
    auto scale_value = converter.ToFloat(args, kIndex17);
    auto pre_tokens = converter.ToInt(args, kIndex18);
    auto next_tokens = converter.ToInt(args, kIndex19);
    auto inner_precise = converter.ToInt(args, kIndex20);
    auto input_layout = converter.ToInt(args, kIndex21);
    auto sparse_mode = converter.ToInt(args, kIndex22);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [query, key, value, dy, pse_shift, drop_mask, padding_mask, atten_mask, softmax_max, softmax_sum, softmax_in, attention_in, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FlashAttentionScoreGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto query_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(query, true, op_run_info->requires_grad);
          auto key_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(key, true, op_run_info->requires_grad);
          auto value_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(value, true, op_run_info->requires_grad);
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);
          auto pse_shift_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(pse_shift, true, op_run_info->requires_grad);
          auto drop_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(drop_mask, true, op_run_info->requires_grad);
          auto padding_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(padding_mask, true, op_run_info->requires_grad);
          auto atten_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(atten_mask, true, op_run_info->requires_grad);
          auto softmax_max_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(softmax_max, true, op_run_info->requires_grad);
          auto softmax_sum_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(softmax_sum, true, op_run_info->requires_grad);
          auto softmax_in_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(softmax_in, true, op_run_info->requires_grad);
          auto attention_in_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(attention_in, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(FlashAttentionScoreGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_query_tensor, cast_key_tensor, cast_value_tensor, cast_dy_tensor, cast_pse_shift_optional, cast_drop_mask_optional, cast_padding_mask_optional, cast_atten_mask_optional, cast_softmax_max_optional, cast_softmax_sum_optional, cast_softmax_in_optional, cast_attention_in_optional, cast_prefix, cast_actual_seq_qlen, cast_actual_seq_kvlen, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, query_tensor, key_tensor, value_tensor, dy_tensor, pse_shift_optional, drop_mask_optional, padding_mask_optional, atten_mask_optional, softmax_max_optional, softmax_sum_optional, softmax_in_optional, attention_in_optional, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);

          // Run op
          (void)op->Call(cast_query_tensor, cast_key_tensor, cast_value_tensor, cast_dy_tensor, cast_pse_shift_optional, cast_drop_mask_optional, cast_padding_mask_optional, cast_atten_mask_optional, cast_softmax_max_optional, cast_softmax_sum_optional, cast_softmax_in_optional, cast_attention_in_optional, cast_prefix, cast_actual_seq_qlen, cast_actual_seq_kvlen, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode);
          auto pse_shift_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_pse_shift_optional);
          auto drop_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_drop_mask_optional);
          auto padding_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_padding_mask_optional);
          auto atten_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_atten_mask_optional);
          auto softmax_max_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_softmax_max_optional);
          auto softmax_sum_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_softmax_sum_optional);
          auto softmax_in_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_softmax_in_optional);
          auto attention_in_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_attention_in_optional);
          auto prefix_value = PyNativeAlgo::PyBoost::OptionalToValue(prefix);
          auto actual_seq_qlen_value = PyNativeAlgo::PyBoost::OptionalToValue(actual_seq_qlen);
          auto actual_seq_kvlen_value = PyNativeAlgo::PyBoost::OptionalToValue(actual_seq_kvlen);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_query_tensor, cast_key_tensor, cast_value_tensor, cast_dy_tensor, pse_shift_value, drop_mask_value, padding_mask_value, atten_mask_value, softmax_max_value, softmax_sum_value, softmax_in_value, attention_in_value, prefix_value, actual_seq_qlen_value, actual_seq_kvlen_value, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_query_tensor, cast_key_tensor, cast_value_tensor, cast_dy_tensor, pse_shift_value, drop_mask_value, padding_mask_value, atten_mask_value, softmax_max_value, softmax_sum_value, softmax_in_value, attention_in_value, prefix_value, actual_seq_qlen_value, actual_seq_kvlen_value, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FlashAttentionScoreGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FlashAttentionScoreGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FlashAttentionScoreGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FlashAttentionScoreGrad_Base(prim, args[1]);
}

class FlashAttentionScoreGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FlashAttentionScoreGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FlashAttentionScoreGradPrimAdapter() = default;
   std::string name() override { return "FlashAttentionScoreGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FlashAttentionScoreGrad", false, true);
     return Pyboost_FlashAttentionScoreGrad_Base(prim::kPrimFlashAttentionScoreGrad, args);
   }
};


py::object Pyboost_FlashAttentionScore_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FlashAttentionScore start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFlashAttentionScore.signatures_;
    static Converter converter(&ops::gFlashAttentionScore);
    converter.Parse(args);
    auto query = converter.ToTensor(args, kIndex0);
    auto key = converter.ToTensor(args, kIndex1);
    auto value = converter.ToTensor(args, kIndex2);
    auto real_shift = converter.ToTensorOptional(args, kIndex3);
    auto drop_mask = converter.ToTensorOptional(args, kIndex4);
    auto padding_mask = converter.ToTensorOptional(args, kIndex5);
    auto attn_mask = converter.ToTensorOptional(args, kIndex6);
    auto prefix = converter.ToIntListOptional<py::tuple>(args, kIndex7);
    auto actual_seq_qlen = converter.ToIntListOptional<py::tuple>(args, kIndex8);
    auto actual_seq_kvlen = converter.ToIntListOptional<py::tuple>(args, kIndex9);
    auto head_num = converter.ToInt(args, kIndex10);
    auto keep_prob = converter.ToFloat(args, kIndex11);
    auto scale_value = converter.ToFloat(args, kIndex12);
    auto pre_tokens = converter.ToInt(args, kIndex13);
    auto next_tokens = converter.ToInt(args, kIndex14);
    auto inner_precise = converter.ToInt(args, kIndex15);
    auto input_layout = converter.ToInt(args, kIndex16);
    auto sparse_mode = converter.ToInt(args, kIndex17);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [query, key, value, real_shift, drop_mask, padding_mask, attn_mask, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FlashAttentionScore start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto query_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(query, true, op_run_info->requires_grad);
          auto key_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(key, true, op_run_info->requires_grad);
          auto value_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(value, true, op_run_info->requires_grad);
          auto real_shift_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(real_shift, true, op_run_info->requires_grad);
          auto drop_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(drop_mask, true, op_run_info->requires_grad);
          auto padding_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(padding_mask, true, op_run_info->requires_grad);
          auto attn_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(attn_mask, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(FlashAttentionScore, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_query_tensor, cast_key_tensor, cast_value_tensor, cast_real_shift_optional, cast_drop_mask_optional, cast_padding_mask_optional, cast_attn_mask_optional, cast_prefix, cast_actual_seq_qlen, cast_actual_seq_kvlen, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, query_tensor, key_tensor, value_tensor, real_shift_optional, drop_mask_optional, padding_mask_optional, attn_mask_optional, prefix, actual_seq_qlen, actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);

          // Run op
          (void)op->Call(cast_query_tensor, cast_key_tensor, cast_value_tensor, cast_real_shift_optional, cast_drop_mask_optional, cast_padding_mask_optional, cast_attn_mask_optional, cast_prefix, cast_actual_seq_qlen, cast_actual_seq_kvlen, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode);
          auto real_shift_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_real_shift_optional);
          auto drop_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_drop_mask_optional);
          auto padding_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_padding_mask_optional);
          auto attn_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_attn_mask_optional);
          auto prefix_value = PyNativeAlgo::PyBoost::OptionalToValue(prefix);
          auto actual_seq_qlen_value = PyNativeAlgo::PyBoost::OptionalToValue(actual_seq_qlen);
          auto actual_seq_kvlen_value = PyNativeAlgo::PyBoost::OptionalToValue(actual_seq_kvlen);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_query_tensor, cast_key_tensor, cast_value_tensor, real_shift_value, drop_mask_value, padding_mask_value, attn_mask_value, prefix_value, actual_seq_qlen_value, actual_seq_kvlen_value, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_query_tensor, cast_key_tensor, cast_value_tensor, real_shift_value, drop_mask_value, padding_mask_value, attn_mask_value, prefix_value, actual_seq_qlen_value, actual_seq_kvlen_value, cast_head_num, cast_keep_prob, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_inner_precise, cast_input_layout, cast_sparse_mode});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FlashAttentionScore end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FlashAttentionScore end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FlashAttentionScore(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FlashAttentionScore_Base(prim, args[1]);
}

class FlashAttentionScorePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FlashAttentionScorePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FlashAttentionScorePrimAdapter() = default;
   std::string name() override { return "FlashAttentionScore"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FlashAttentionScore", false, true);
     return Pyboost_FlashAttentionScore_Base(prim::kPrimFlashAttentionScore, args);
   }
};


py::object Pyboost_FlattenExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FlattenExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFlattenExt.signatures_;
    static Converter converter(&ops::gFlattenExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto start_dim = converter.ToInt(args, kIndex1);
    auto end_dim = converter.ToInt(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, start_dim, end_dim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FlattenExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(FlattenExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_start_dim, cast_end_dim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, start_dim, end_dim);

          // Run op
          (void)op->Call(cast_input_tensor, cast_start_dim, cast_end_dim);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_start_dim, cast_end_dim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_start_dim, cast_end_dim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FlattenExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FlattenExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FlattenExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FlattenExt_Base(prim, args[1]);
}

class FlattenExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FlattenExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FlattenExtPrimAdapter() = default;
   std::string name() override { return "FlattenExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FlattenExt", false, true);
     return Pyboost_FlattenExt_Base(prim::kPrimFlattenExt, args);
   }
};


py::object Pyboost_Floor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Floor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFloor.signatures_;
    static Converter converter(&ops::gFloor);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Floor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Floor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Floor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Floor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Floor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Floor_Base(prim, args[1]);
}

class FloorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FloorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FloorPrimAdapter() = default;
   std::string name() override { return "Floor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Floor", false, true);
     return Pyboost_Floor_Base(prim::kPrimFloor, args);
   }
};


py::object Pyboost_GatherDGradV2_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GatherDGradV2 start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGatherDGradV2.signatures_;
    static Converter converter(&ops::gGatherDGradV2);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto index = converter.ToTensor(args, kIndex2);
    auto dout = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, dim, index, dout](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GatherDGradV2 start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto index_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(index, true, op_run_info->requires_grad);
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GatherDGradV2, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_dim, cast_index_tensor, cast_dout_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, dim, index_tensor, dout_tensor);

          // Run op
          (void)op->Call(cast_x_tensor, cast_dim, cast_index_tensor, cast_dout_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_dim, cast_index_tensor, cast_dout_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_dim, cast_index_tensor, cast_dout_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GatherDGradV2 end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GatherDGradV2 end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GatherDGradV2(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GatherDGradV2_Base(prim, args[1]);
}

class GatherDGradV2PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GatherDGradV2PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GatherDGradV2PrimAdapter() = default;
   std::string name() override { return "GatherDGradV2"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GatherDGradV2", false, true);
     return Pyboost_GatherDGradV2_Base(prim::kPrimGatherDGradV2, args);
   }
};


py::object Pyboost_GatherD_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GatherD start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGatherD.signatures_;
    static Converter converter(&ops::gGatherD);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto index = converter.ToTensor(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, dim, index](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GatherD start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto index_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(index, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GatherD, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_dim, cast_index_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, dim, index_tensor);

          // Run op
          (void)op->Call(cast_x_tensor, cast_dim, cast_index_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_dim, cast_index_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_dim, cast_index_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GatherD end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GatherD end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GatherD(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GatherD_Base(prim, args[1]);
}

class GatherDPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GatherDPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GatherDPrimAdapter() = default;
   std::string name() override { return "GatherD"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GatherD", false, true);
     return Pyboost_GatherD_Base(prim::kPrimGatherD, args);
   }
};


py::object Pyboost_GeLUGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GeLUGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGeLUGrad.signatures_;
    static Converter converter(&ops::gGeLUGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);
    auto y = converter.ToTensor(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, x, y](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GeLUGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GeLUGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_x_tensor, cast_y_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, x_tensor, y_tensor);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_x_tensor, cast_y_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_x_tensor, cast_y_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_x_tensor, cast_y_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GeLUGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GeLUGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GeLUGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GeLUGrad_Base(prim, args[1]);
}

class GeLUGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GeLUGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GeLUGradPrimAdapter() = default;
   std::string name() override { return "GeLUGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GeLUGrad", false, true);
     return Pyboost_GeLUGrad_Base(prim::kPrimGeLUGrad, args);
   }
};


py::object Pyboost_GeLU_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GeLU start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGeLU.signatures_;
    static Converter converter(&ops::gGeLU);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GeLU start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GeLU, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GeLU end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GeLU end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GeLU(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GeLU_Base(prim, args[1]);
}

class GeLUPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GeLUPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GeLUPrimAdapter() = default;
   std::string name() override { return "GeLU"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GeLU", false, true);
     return Pyboost_GeLU_Base(prim::kPrimGeLU, args);
   }
};


py::object Pyboost_Generator_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Generator start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGenerator.signatures_;
    static Converter converter(&ops::gGenerator);
    converter.Parse(args);
    auto cmd = converter.ToInt(args, kIndex0);
    auto inputs = converter.ToTensorList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [cmd, inputs](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Generator start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto inputs_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(inputs, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Generator, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_cmd, cast_inputs_tensor_list] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, cmd, inputs_tensor_list);

          // Run op
          (void)op->Call(cast_cmd, cast_inputs_tensor_list);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_cmd, cast_inputs_tensor_list});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_cmd, cast_inputs_tensor_list});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Generator end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Generator end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Generator(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Generator_Base(prim, args[1]);
}

class GeneratorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GeneratorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GeneratorPrimAdapter() = default;
   std::string name() override { return "Generator"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Generator", false, true);
     return Pyboost_Generator_Base(prim::kPrimGenerator, args);
   }
};


py::object Pyboost_GreaterEqual_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GreaterEqual start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGreaterEqual.signatures_;
    static Converter converter(&ops::gGreaterEqual);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GreaterEqual start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GreaterEqual, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GreaterEqual end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GreaterEqual end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GreaterEqual(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GreaterEqual_Base(prim, args[1]);
}

class GreaterEqualPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GreaterEqualPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GreaterEqualPrimAdapter() = default;
   std::string name() override { return "GreaterEqual"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GreaterEqual", false, true);
     return Pyboost_GreaterEqual_Base(prim::kPrimGreaterEqual, args);
   }
};


py::object Pyboost_Greater_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Greater start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGreater.signatures_;
    static Converter converter(&ops::gGreater);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Greater start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Greater, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Greater end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Greater end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Greater(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Greater_Base(prim, args[1]);
}

class GreaterPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GreaterPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GreaterPrimAdapter() = default;
   std::string name() override { return "Greater"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Greater", false, true);
     return Pyboost_Greater_Base(prim::kPrimGreater, args);
   }
};


py::object Pyboost_GridSampler2DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler2DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGridSampler2DGrad.signatures_;
    static Converter converter(&ops::gGridSampler2DGrad);
    converter.Parse(args);
    auto grad = converter.ToTensor(args, kIndex0);
    auto input_x = converter.ToTensor(args, kIndex1);
    auto grid = converter.ToTensor(args, kIndex2);
    auto interpolation_mode = converter.ToInt(args, kIndex3);
    auto padding_mode = converter.ToInt(args, kIndex4);
    auto align_corners = converter.ToBool(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad, input_x, grid, interpolation_mode, padding_mode, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler2DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad, true, op_run_info->requires_grad);
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);
          auto grid_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grid, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GridSampler2DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_tensor, input_x_tensor, grid_tensor, interpolation_mode, padding_mode, align_corners);

          // Run op
          (void)op->Call(cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler2DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler2DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GridSampler2DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GridSampler2DGrad_Base(prim, args[1]);
}

class GridSampler2DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GridSampler2DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GridSampler2DGradPrimAdapter() = default;
   std::string name() override { return "GridSampler2DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GridSampler2DGrad", false, true);
     return Pyboost_GridSampler2DGrad_Base(prim::kPrimGridSampler2DGrad, args);
   }
};


py::object Pyboost_GridSampler2D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler2D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGridSampler2D.signatures_;
    static Converter converter(&ops::gGridSampler2D);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto grid = converter.ToTensor(args, kIndex1);
    auto interpolation_mode = converter.ToInt(args, kIndex2);
    auto padding_mode = converter.ToInt(args, kIndex3);
    auto align_corners = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, grid, interpolation_mode, padding_mode, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler2D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);
          auto grid_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grid, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GridSampler2D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, grid_tensor, interpolation_mode, padding_mode, align_corners);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler2D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler2D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GridSampler2D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GridSampler2D_Base(prim, args[1]);
}

class GridSampler2DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GridSampler2DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GridSampler2DPrimAdapter() = default;
   std::string name() override { return "GridSampler2D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GridSampler2D", false, true);
     return Pyboost_GridSampler2D_Base(prim::kPrimGridSampler2D, args);
   }
};


py::object Pyboost_GridSampler3DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler3DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGridSampler3DGrad.signatures_;
    static Converter converter(&ops::gGridSampler3DGrad);
    converter.Parse(args);
    auto grad = converter.ToTensor(args, kIndex0);
    auto input_x = converter.ToTensor(args, kIndex1);
    auto grid = converter.ToTensor(args, kIndex2);
    auto interpolation_mode = converter.ToInt(args, kIndex3);
    auto padding_mode = converter.ToInt(args, kIndex4);
    auto align_corners = converter.ToBool(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad, input_x, grid, interpolation_mode, padding_mode, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler3DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad, true, op_run_info->requires_grad);
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);
          auto grid_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grid, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GridSampler3DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_tensor, input_x_tensor, grid_tensor, interpolation_mode, padding_mode, align_corners);

          // Run op
          (void)op->Call(cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_tensor, cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler3DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler3DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GridSampler3DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GridSampler3DGrad_Base(prim, args[1]);
}

class GridSampler3DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GridSampler3DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GridSampler3DGradPrimAdapter() = default;
   std::string name() override { return "GridSampler3DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GridSampler3DGrad", false, true);
     return Pyboost_GridSampler3DGrad_Base(prim::kPrimGridSampler3DGrad, args);
   }
};


py::object Pyboost_GridSampler3D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler3D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGridSampler3D.signatures_;
    static Converter converter(&ops::gGridSampler3D);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto grid = converter.ToTensor(args, kIndex1);
    auto interpolation_mode = converter.ToInt(args, kIndex2);
    auto padding_mode = converter.ToInt(args, kIndex3);
    auto align_corners = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, grid, interpolation_mode, padding_mode, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler3D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);
          auto grid_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grid, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GridSampler3D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, grid_tensor, interpolation_mode, padding_mode, align_corners);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_grid_tensor, cast_interpolation_mode, cast_padding_mode, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GridSampler3D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GridSampler3D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GridSampler3D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GridSampler3D_Base(prim, args[1]);
}

class GridSampler3DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GridSampler3DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GridSampler3DPrimAdapter() = default;
   std::string name() override { return "GridSampler3D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GridSampler3D", false, true);
     return Pyboost_GridSampler3D_Base(prim::kPrimGridSampler3D, args);
   }
};


py::object Pyboost_GroupNormGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GroupNormGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGroupNormGrad.signatures_;
    static Converter converter(&ops::gGroupNormGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);
    auto mean = converter.ToTensor(args, kIndex2);
    auto rstd = converter.ToTensor(args, kIndex3);
    auto gamma_opt = converter.ToTensor(args, kIndex4);
    auto num_groups = converter.ToInt(args, kIndex5);
    auto dx_is_require = converter.ToBool(args, kIndex6);
    auto dgamma_is_require = converter.ToBool(args, kIndex7);
    auto dbeta_is_require = converter.ToBool(args, kIndex8);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, x, mean, rstd, gamma_opt, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GroupNormGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mean, true, op_run_info->requires_grad);
          auto rstd_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(rstd, true, op_run_info->requires_grad);
          auto gamma_opt_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(gamma_opt, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GroupNormGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_x_tensor, cast_mean_tensor, cast_rstd_tensor, cast_gamma_opt_tensor, cast_num_groups, cast_dx_is_require, cast_dgamma_is_require, cast_dbeta_is_require] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_x_tensor, cast_mean_tensor, cast_rstd_tensor, cast_gamma_opt_tensor, cast_num_groups, cast_dx_is_require, cast_dgamma_is_require, cast_dbeta_is_require);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_x_tensor, cast_mean_tensor, cast_rstd_tensor, cast_gamma_opt_tensor, cast_num_groups, cast_dx_is_require, cast_dgamma_is_require, cast_dbeta_is_require});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_x_tensor, cast_mean_tensor, cast_rstd_tensor, cast_gamma_opt_tensor, cast_num_groups, cast_dx_is_require, cast_dgamma_is_require, cast_dbeta_is_require});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GroupNormGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GroupNormGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GroupNormGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GroupNormGrad_Base(prim, args[1]);
}

class GroupNormGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GroupNormGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GroupNormGradPrimAdapter() = default;
   std::string name() override { return "GroupNormGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GroupNormGrad", false, true);
     return Pyboost_GroupNormGrad_Base(prim::kPrimGroupNormGrad, args);
   }
};


py::object Pyboost_GroupNorm_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GroupNorm start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGroupNorm.signatures_;
    static Converter converter(&ops::gGroupNorm);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto num_groups = converter.ToInt(args, kIndex1);
    auto weight = converter.ToTensorOptional(args, kIndex2);
    auto bias = converter.ToTensorOptional(args, kIndex3);
    auto eps = converter.ToFloat(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, num_groups, weight, bias, eps](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GroupNorm start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GroupNorm, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_num_groups, cast_weight_optional, cast_bias_optional, cast_eps] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, num_groups, weight_optional, bias_optional, eps);

          // Run op
          (void)op->Call(cast_input_tensor, cast_num_groups, cast_weight_optional, cast_bias_optional, cast_eps);
          auto weight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_weight_optional);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_num_groups, weight_value, bias_value, cast_eps});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_num_groups, weight_value, bias_value, cast_eps});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GroupNorm end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GroupNorm end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GroupNorm(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GroupNorm_Base(prim, args[1]);
}

class GroupNormPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GroupNormPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GroupNormPrimAdapter() = default;
   std::string name() override { return "GroupNorm"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GroupNorm", false, true);
     return Pyboost_GroupNorm_Base(prim::kPrimGroupNorm, args);
   }
};


py::object Pyboost_Identity_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Identity start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gIdentity.signatures_;
    static Converter converter(&ops::gIdentity);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Identity start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Identity, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor);

          // Run op
          (void)op->Call(cast_input_x_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Identity end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Identity end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Identity(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Identity_Base(prim, args[1]);
}

class IdentityPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   IdentityPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~IdentityPrimAdapter() = default;
   std::string name() override { return "Identity"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Identity", false, true);
     return Pyboost_Identity_Base(prim::kPrimIdentity, args);
   }
};


py::object Pyboost_Im2ColExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Im2ColExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gIm2ColExt.signatures_;
    static Converter converter(&ops::gIm2ColExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex2);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex3);
    auto stride = converter.ToIntList<py::tuple>(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, kernel_size, dilation, padding, stride](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Im2ColExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Im2ColExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, kernel_size, dilation, padding, stride);

          // Run op
          (void)op->Call(cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_kernel_size, cast_dilation, cast_padding, cast_stride});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Im2ColExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Im2ColExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Im2ColExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Im2ColExt_Base(prim, args[1]);
}

class Im2ColExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   Im2ColExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~Im2ColExtPrimAdapter() = default;
   std::string name() override { return "Im2ColExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Im2ColExt", false, true);
     return Pyboost_Im2ColExt_Base(prim::kPrimIm2ColExt, args);
   }
};


py::object Pyboost_IndexAddExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_IndexAddExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gIndexAddExt.signatures_;
    static Converter converter(&ops::gIndexAddExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto index = converter.ToTensor(args, kIndex1);
    auto source = converter.ToTensor(args, kIndex2);
    auto axis = converter.ToInt(args, kIndex3);
    auto alpha = converter.ToScalar(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, index, source, axis, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_IndexAddExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto index_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(index, true, op_run_info->requires_grad);
          auto source_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(source, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(IndexAddExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 2}};
          auto [cast_input_tensor, cast_index_tensor, cast_source_tensor, cast_axis, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, index_tensor, source_tensor, axis, alpha);

          // Run op
          (void)op->Call(cast_input_tensor, cast_index_tensor, cast_source_tensor, cast_axis, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_index_tensor, cast_source_tensor, cast_axis, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_index_tensor, cast_source_tensor, cast_axis, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_IndexAddExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_IndexAddExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_IndexAddExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_IndexAddExt_Base(prim, args[1]);
}

class IndexAddExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   IndexAddExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~IndexAddExtPrimAdapter() = default;
   std::string name() override { return "IndexAddExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "IndexAddExt", false, true);
     return Pyboost_IndexAddExt_Base(prim::kPrimIndexAddExt, args);
   }
};


py::object Pyboost_IndexSelect_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_IndexSelect start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gIndexSelect.signatures_;
    static Converter converter(&ops::gIndexSelect);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto index = converter.ToTensor(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, index](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_IndexSelect start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto index_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(index, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(IndexSelect, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_index_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, index_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_index_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dim, cast_index_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dim, cast_index_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_IndexSelect end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_IndexSelect end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_IndexSelect(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_IndexSelect_Base(prim, args[1]);
}

class IndexSelectPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   IndexSelectPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~IndexSelectPrimAdapter() = default;
   std::string name() override { return "IndexSelect"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "IndexSelect", false, true);
     return Pyboost_IndexSelect_Base(prim::kPrimIndexSelect, args);
   }
};


py::object Pyboost_IsClose_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_IsClose start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gIsClose.signatures_;
    static Converter converter(&ops::gIsClose);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);
    auto rtol = converter.ToFloat(args, kIndex2);
    auto atol = converter.ToFloat(args, kIndex3);
    auto equal_nan = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other, rtol, atol, equal_nan](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_IsClose start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(IsClose, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_other_tensor, cast_rtol, cast_atol, cast_equal_nan] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, other_tensor, rtol, atol, equal_nan);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor, cast_rtol, cast_atol, cast_equal_nan);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor, cast_rtol, cast_atol, cast_equal_nan});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor, cast_rtol, cast_atol, cast_equal_nan});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_IsClose end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_IsClose end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_IsClose(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_IsClose_Base(prim, args[1]);
}

class IsClosePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   IsClosePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~IsClosePrimAdapter() = default;
   std::string name() override { return "IsClose"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "IsClose", false, true);
     return Pyboost_IsClose_Base(prim::kPrimIsClose, args);
   }
};


py::object Pyboost_IsFinite_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_IsFinite start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gIsFinite.signatures_;
    static Converter converter(&ops::gIsFinite);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_IsFinite start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(IsFinite, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor);

          // Run op
          (void)op->Call(cast_x_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_IsFinite end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_IsFinite end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_IsFinite(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_IsFinite_Base(prim, args[1]);
}

class IsFinitePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   IsFinitePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~IsFinitePrimAdapter() = default;
   std::string name() override { return "IsFinite"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "IsFinite", false, true);
     return Pyboost_IsFinite_Base(prim::kPrimIsFinite, args);
   }
};


py::object Pyboost_LayerNormExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LayerNormExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLayerNormExt.signatures_;
    static Converter converter(&ops::gLayerNormExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto normalized_shape = converter.ToIntList<py::tuple>(args, kIndex1);
    auto weight = converter.ToTensorOptional(args, kIndex2);
    auto bias = converter.ToTensorOptional(args, kIndex3);
    auto eps = converter.ToFloat(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, normalized_shape, weight, bias, eps](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LayerNormExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto weight_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LayerNormExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_normalized_shape, cast_weight_optional, cast_bias_optional, cast_eps] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, normalized_shape, weight_optional, bias_optional, eps);

          // Run op
          (void)op->Call(cast_input_tensor, cast_normalized_shape, cast_weight_optional, cast_bias_optional, cast_eps);
          auto weight_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_weight_optional);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_normalized_shape, weight_value, bias_value, cast_eps});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_normalized_shape, weight_value, bias_value, cast_eps});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LayerNormExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LayerNormExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LayerNormExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LayerNormExt_Base(prim, args[1]);
}

class LayerNormExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LayerNormExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LayerNormExtPrimAdapter() = default;
   std::string name() override { return "LayerNormExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LayerNormExt", false, true);
     return Pyboost_LayerNormExt_Base(prim::kPrimLayerNormExt, args);
   }
};


py::object Pyboost_LayerNormGradExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LayerNormGradExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLayerNormGradExt.signatures_;
    static Converter converter(&ops::gLayerNormGradExt);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);
    auto normalized_shape = converter.ToIntList<py::tuple>(args, kIndex2);
    auto mean = converter.ToTensor(args, kIndex3);
    auto variance = converter.ToTensor(args, kIndex4);
    auto gamma = converter.ToTensor(args, kIndex5);
    auto beta = converter.ToTensor(args, kIndex6);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, x, normalized_shape, mean, variance, gamma, beta](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LayerNormGradExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mean, true, op_run_info->requires_grad);
          auto variance_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(variance, true, op_run_info->requires_grad);
          auto gamma_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(gamma, true, op_run_info->requires_grad);
          auto beta_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(beta, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LayerNormGradExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_x_tensor, cast_normalized_shape, cast_mean_tensor, cast_variance_tensor, cast_gamma_tensor, cast_beta_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, x_tensor, normalized_shape, mean_tensor, variance_tensor, gamma_tensor, beta_tensor);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_x_tensor, cast_normalized_shape, cast_mean_tensor, cast_variance_tensor, cast_gamma_tensor, cast_beta_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_x_tensor, cast_normalized_shape, cast_mean_tensor, cast_variance_tensor, cast_gamma_tensor, cast_beta_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_x_tensor, cast_normalized_shape, cast_mean_tensor, cast_variance_tensor, cast_gamma_tensor, cast_beta_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LayerNormGradExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LayerNormGradExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LayerNormGradExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LayerNormGradExt_Base(prim, args[1]);
}

class LayerNormGradExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LayerNormGradExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LayerNormGradExtPrimAdapter() = default;
   std::string name() override { return "LayerNormGradExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LayerNormGradExt", false, true);
     return Pyboost_LayerNormGradExt_Base(prim::kPrimLayerNormGradExt, args);
   }
};


py::object Pyboost_LeakyReLUExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LeakyReLUExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLeakyReLUExt.signatures_;
    static Converter converter(&ops::gLeakyReLUExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto negative_slope = converter.ToScalar(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, negative_slope](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LeakyReLUExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LeakyReLUExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_negative_slope] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, negative_slope);

          // Run op
          (void)op->Call(cast_input_tensor, cast_negative_slope);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_negative_slope});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_negative_slope});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LeakyReLUExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LeakyReLUExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LeakyReLUExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LeakyReLUExt_Base(prim, args[1]);
}

class LeakyReLUExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LeakyReLUExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LeakyReLUExtPrimAdapter() = default;
   std::string name() override { return "LeakyReLUExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LeakyReLUExt", false, true);
     return Pyboost_LeakyReLUExt_Base(prim::kPrimLeakyReLUExt, args);
   }
};


py::object Pyboost_LeakyReLUGradExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LeakyReLUGradExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLeakyReLUGradExt.signatures_;
    static Converter converter(&ops::gLeakyReLUGradExt);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto negative_slope = converter.ToScalar(args, kIndex2);
    auto is_result = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input, negative_slope, is_result](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LeakyReLUGradExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LeakyReLUGradExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_tensor, cast_negative_slope, cast_is_result] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_tensor, negative_slope, is_result);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_tensor, cast_negative_slope, cast_is_result);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_tensor, cast_negative_slope, cast_is_result});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_tensor, cast_negative_slope, cast_is_result});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LeakyReLUGradExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LeakyReLUGradExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LeakyReLUGradExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LeakyReLUGradExt_Base(prim, args[1]);
}

class LeakyReLUGradExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LeakyReLUGradExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LeakyReLUGradExtPrimAdapter() = default;
   std::string name() override { return "LeakyReLUGradExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LeakyReLUGradExt", false, true);
     return Pyboost_LeakyReLUGradExt_Base(prim::kPrimLeakyReLUGradExt, args);
   }
};


py::object Pyboost_LessEqual_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LessEqual start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLessEqual.signatures_;
    static Converter converter(&ops::gLessEqual);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LessEqual start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LessEqual, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LessEqual end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LessEqual end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LessEqual(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LessEqual_Base(prim, args[1]);
}

class LessEqualPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LessEqualPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LessEqualPrimAdapter() = default;
   std::string name() override { return "LessEqual"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LessEqual", false, true);
     return Pyboost_LessEqual_Base(prim::kPrimLessEqual, args);
   }
};


py::object Pyboost_Less_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Less start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLess.signatures_;
    static Converter converter(&ops::gLess);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Less start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Less, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Less end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Less end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Less(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Less_Base(prim, args[1]);
}

class LessPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LessPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LessPrimAdapter() = default;
   std::string name() override { return "Less"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Less", false, true);
     return Pyboost_Less_Base(prim::kPrimLess, args);
   }
};


py::object Pyboost_LinSpaceExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LinSpaceExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLinSpaceExt.signatures_;
    static Converter converter(&ops::gLinSpaceExt);
    converter.Parse(args);
    auto start = converter.ToScalar(args, kIndex0);
    auto end = converter.ToScalar(args, kIndex1);
    auto steps = converter.ToInt(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [start, end, steps, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LinSpaceExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(LinSpaceExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_start, cast_end, cast_steps, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, start, end, steps, dtype);

          // Run op
          (void)op->Call(cast_start, cast_end, cast_steps, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_start, cast_end, cast_steps, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_start, cast_end, cast_steps, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LinSpaceExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LinSpaceExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LinSpaceExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LinSpaceExt_Base(prim, args[1]);
}

class LinSpaceExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LinSpaceExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LinSpaceExtPrimAdapter() = default;
   std::string name() override { return "LinSpaceExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LinSpaceExt", false, true);
     return Pyboost_LinSpaceExt_Base(prim::kPrimLinSpaceExt, args);
   }
};


py::object Pyboost_Log_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Log start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLog.signatures_;
    static Converter converter(&ops::gLog);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Log start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Log, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Log end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Log end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Log(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Log_Base(prim, args[1]);
}

class LogPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LogPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LogPrimAdapter() = default;
   std::string name() override { return "Log"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Log", false, true);
     return Pyboost_Log_Base(prim::kPrimLog, args);
   }
};


py::object Pyboost_LogicalAnd_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LogicalAnd start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLogicalAnd.signatures_;
    static Converter converter(&ops::gLogicalAnd);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto y = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, y](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LogicalAnd start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LogicalAnd, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_x_tensor, cast_y_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, x_tensor, y_tensor);

          // Run op
          (void)op->Call(cast_x_tensor, cast_y_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_y_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_y_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LogicalAnd end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LogicalAnd end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LogicalAnd(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LogicalAnd_Base(prim, args[1]);
}

class LogicalAndPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LogicalAndPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LogicalAndPrimAdapter() = default;
   std::string name() override { return "LogicalAnd"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LogicalAnd", false, true);
     return Pyboost_LogicalAnd_Base(prim::kPrimLogicalAnd, args);
   }
};


py::object Pyboost_LogicalNot_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LogicalNot start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLogicalNot.signatures_;
    static Converter converter(&ops::gLogicalNot);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LogicalNot start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LogicalNot, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LogicalNot end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LogicalNot end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LogicalNot(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LogicalNot_Base(prim, args[1]);
}

class LogicalNotPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LogicalNotPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LogicalNotPrimAdapter() = default;
   std::string name() override { return "LogicalNot"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LogicalNot", false, true);
     return Pyboost_LogicalNot_Base(prim::kPrimLogicalNot, args);
   }
};


py::object Pyboost_LogicalOr_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_LogicalOr start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gLogicalOr.signatures_;
    static Converter converter(&ops::gLogicalOr);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto y = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, y](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_LogicalOr start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(LogicalOr, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_x_tensor, cast_y_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, x_tensor, y_tensor);

          // Run op
          (void)op->Call(cast_x_tensor, cast_y_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_y_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_y_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_LogicalOr end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_LogicalOr end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_LogicalOr(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_LogicalOr_Base(prim, args[1]);
}

class LogicalOrPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   LogicalOrPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~LogicalOrPrimAdapter() = default;
   std::string name() override { return "LogicalOr"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "LogicalOr", false, true);
     return Pyboost_LogicalOr_Base(prim::kPrimLogicalOr, args);
   }
};


py::object Pyboost_MaskedFill_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MaskedFill start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMaskedFill.signatures_;
    static Converter converter(&ops::gMaskedFill);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto mask = converter.ToTensor(args, kIndex1);
    auto value = converter.ToTensor(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, mask, value](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaskedFill start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);
          auto mask_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mask, true, op_run_info->requires_grad);
          auto value_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(value, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MaskedFill, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_mask_tensor, cast_value_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, mask_tensor, value_tensor);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_mask_tensor, cast_value_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_mask_tensor, cast_value_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_mask_tensor, cast_value_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaskedFill end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MaskedFill end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MaskedFill(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MaskedFill_Base(prim, args[1]);
}

class MaskedFillPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaskedFillPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaskedFillPrimAdapter() = default;
   std::string name() override { return "MaskedFill"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MaskedFill", false, true);
     return Pyboost_MaskedFill_Base(prim::kPrimMaskedFill, args);
   }
};


py::object Pyboost_MatMulExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MatMulExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMatMulExt.signatures_;
    static Converter converter(&ops::gMatMulExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto mat2 = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, mat2](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MatMulExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto mat2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mat2, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MatMulExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_mat2_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, mat2_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_mat2_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_mat2_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_mat2_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MatMulExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MatMulExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MatMulExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MatMulExt_Base(prim, args[1]);
}

class MatMulExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MatMulExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MatMulExtPrimAdapter() = default;
   std::string name() override { return "MatMulExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MatMulExt", false, true);
     return Pyboost_MatMulExt_Base(prim::kPrimMatMulExt, args);
   }
};


py::object Pyboost_MatMul_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MatMul start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMatMul.signatures_;
    static Converter converter(&ops::gMatMul);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto mat2 = converter.ToTensor(args, kIndex1);
    auto transpose_a = converter.ToBool(args, kIndex2);
    auto transpose_b = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, mat2, transpose_a, transpose_b](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MatMul start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto mat2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mat2, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MatMul, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_mat2_tensor, cast_transpose_a, cast_transpose_b] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, mat2_tensor, transpose_a, transpose_b);

          // Run op
          (void)op->Call(cast_input_tensor, cast_mat2_tensor, cast_transpose_a, cast_transpose_b);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_mat2_tensor, cast_transpose_a, cast_transpose_b});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_mat2_tensor, cast_transpose_a, cast_transpose_b});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MatMul end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MatMul end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MatMul(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MatMul_Base(prim, args[1]);
}

class MatMulPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MatMulPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MatMulPrimAdapter() = default;
   std::string name() override { return "MatMul"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MatMul", false, true);
     return Pyboost_MatMul_Base(prim::kPrimMatMul, args);
   }
};


py::object Pyboost_MatrixInverseExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MatrixInverseExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMatrixInverseExt.signatures_;
    static Converter converter(&ops::gMatrixInverseExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MatrixInverseExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MatrixInverseExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MatrixInverseExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MatrixInverseExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MatrixInverseExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MatrixInverseExt_Base(prim, args[1]);
}

class MatrixInverseExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MatrixInverseExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MatrixInverseExtPrimAdapter() = default;
   std::string name() override { return "MatrixInverseExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MatrixInverseExt", false, true);
     return Pyboost_MatrixInverseExt_Base(prim::kPrimMatrixInverseExt, args);
   }
};


py::object Pyboost_Max_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Max start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMax.signatures_;
    static Converter converter(&ops::gMax);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Max start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Max, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Max end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Max end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Max(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Max_Base(prim, args[1]);
}

class MaxPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaxPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaxPrimAdapter() = default;
   std::string name() override { return "Max"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Max", false, true);
     return Pyboost_Max_Base(prim::kPrimMax, args);
   }
};


py::object Pyboost_MaxPoolGradWithIndices_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolGradWithIndices start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMaxPoolGradWithIndices.signatures_;
    static Converter converter(&ops::gMaxPoolGradWithIndices);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto grad = converter.ToTensor(args, kIndex1);
    auto argmax = converter.ToTensor(args, kIndex2);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex3);
    auto strides = converter.ToIntListOptional<py::tuple>(args, kIndex4);
    auto pads = converter.ToIntList<py::tuple>(args, kIndex5);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex6);
    auto ceil_mode = converter.ToBool(args, kIndex7);
    auto argmax_type = converter.ToDtype(args, kIndex8);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, grad, argmax, kernel_size, strides, pads, dilation, ceil_mode, argmax_type](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolGradWithIndices start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto grad_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad, true, op_run_info->requires_grad);
          auto argmax_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(argmax, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MaxPoolGradWithIndices, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_grad_tensor, cast_argmax_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, grad_tensor, argmax_tensor, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);

          // Run op
          (void)op->Call(cast_x_tensor, cast_grad_tensor, cast_argmax_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type);
          auto strides_value = PyNativeAlgo::PyBoost::OptionalToValue(strides);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_grad_tensor, cast_argmax_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_grad_tensor, cast_argmax_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolGradWithIndices end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolGradWithIndices end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MaxPoolGradWithIndices(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MaxPoolGradWithIndices_Base(prim, args[1]);
}

class MaxPoolGradWithIndicesPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaxPoolGradWithIndicesPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaxPoolGradWithIndicesPrimAdapter() = default;
   std::string name() override { return "MaxPoolGradWithIndices"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MaxPoolGradWithIndices", false, true);
     return Pyboost_MaxPoolGradWithIndices_Base(prim::kPrimMaxPoolGradWithIndices, args);
   }
};


py::object Pyboost_MaxPoolGradWithMask_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolGradWithMask start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMaxPoolGradWithMask.signatures_;
    static Converter converter(&ops::gMaxPoolGradWithMask);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto grad = converter.ToTensor(args, kIndex1);
    auto mask = converter.ToTensor(args, kIndex2);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex3);
    auto strides = converter.ToIntListOptional<py::tuple>(args, kIndex4);
    auto pads = converter.ToIntList<py::tuple>(args, kIndex5);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex6);
    auto ceil_mode = converter.ToBool(args, kIndex7);
    auto argmax_type = converter.ToDtype(args, kIndex8);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, grad, mask, kernel_size, strides, pads, dilation, ceil_mode, argmax_type](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolGradWithMask start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto grad_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad, true, op_run_info->requires_grad);
          auto mask_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mask, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MaxPoolGradWithMask, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_grad_tensor, cast_mask_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, grad_tensor, mask_tensor, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);

          // Run op
          (void)op->Call(cast_x_tensor, cast_grad_tensor, cast_mask_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type);
          auto strides_value = PyNativeAlgo::PyBoost::OptionalToValue(strides);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_grad_tensor, cast_mask_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_grad_tensor, cast_mask_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolGradWithMask end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolGradWithMask end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MaxPoolGradWithMask(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MaxPoolGradWithMask_Base(prim, args[1]);
}

class MaxPoolGradWithMaskPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaxPoolGradWithMaskPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaxPoolGradWithMaskPrimAdapter() = default;
   std::string name() override { return "MaxPoolGradWithMask"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MaxPoolGradWithMask", false, true);
     return Pyboost_MaxPoolGradWithMask_Base(prim::kPrimMaxPoolGradWithMask, args);
   }
};


py::object Pyboost_MaxPoolWithIndices_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolWithIndices start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMaxPoolWithIndices.signatures_;
    static Converter converter(&ops::gMaxPoolWithIndices);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto strides = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto pads = converter.ToIntList<py::tuple>(args, kIndex3);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex4);
    auto ceil_mode = converter.ToBool(args, kIndex5);
    auto argmax_type = converter.ToDtype(args, kIndex6);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, kernel_size, strides, pads, dilation, ceil_mode, argmax_type](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolWithIndices start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MaxPoolWithIndices, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);

          // Run op
          (void)op->Call(cast_x_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type);
          auto strides_value = PyNativeAlgo::PyBoost::OptionalToValue(strides);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolWithIndices end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolWithIndices end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MaxPoolWithIndices(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MaxPoolWithIndices_Base(prim, args[1]);
}

class MaxPoolWithIndicesPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaxPoolWithIndicesPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaxPoolWithIndicesPrimAdapter() = default;
   std::string name() override { return "MaxPoolWithIndices"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MaxPoolWithIndices", false, true);
     return Pyboost_MaxPoolWithIndices_Base(prim::kPrimMaxPoolWithIndices, args);
   }
};


py::object Pyboost_MaxPoolWithMask_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolWithMask start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMaxPoolWithMask.signatures_;
    static Converter converter(&ops::gMaxPoolWithMask);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto kernel_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto strides = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto pads = converter.ToIntList<py::tuple>(args, kIndex3);
    auto dilation = converter.ToIntList<py::tuple>(args, kIndex4);
    auto ceil_mode = converter.ToBool(args, kIndex5);
    auto argmax_type = converter.ToDtype(args, kIndex6);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, kernel_size, strides, pads, dilation, ceil_mode, argmax_type](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolWithMask start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MaxPoolWithMask, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);

          // Run op
          (void)op->Call(cast_x_tensor, cast_kernel_size, cast_strides, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type);
          auto strides_value = PyNativeAlgo::PyBoost::OptionalToValue(strides);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_kernel_size, strides_value, cast_pads, cast_dilation, cast_ceil_mode, cast_argmax_type});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MaxPoolWithMask end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MaxPoolWithMask end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MaxPoolWithMask(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MaxPoolWithMask_Base(prim, args[1]);
}

class MaxPoolWithMaskPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaxPoolWithMaskPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaxPoolWithMaskPrimAdapter() = default;
   std::string name() override { return "MaxPoolWithMask"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MaxPoolWithMask", false, true);
     return Pyboost_MaxPoolWithMask_Base(prim::kPrimMaxPoolWithMask, args);
   }
};


py::object Pyboost_Maximum_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Maximum start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMaximum.signatures_;
    static Converter converter(&ops::gMaximum);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Maximum start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Maximum, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Maximum end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Maximum end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Maximum(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Maximum_Base(prim, args[1]);
}

class MaximumPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MaximumPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MaximumPrimAdapter() = default;
   std::string name() override { return "Maximum"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Maximum", false, true);
     return Pyboost_Maximum_Base(prim::kPrimMaximum, args);
   }
};


py::object Pyboost_MeanExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MeanExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMeanExt.signatures_;
    static Converter converter(&ops::gMeanExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto keep_dims = converter.ToBool(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis, keep_dims, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MeanExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MeanExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis, cast_keep_dims, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis, keep_dims, dtype);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis, cast_keep_dims, cast_dtype);
          auto axis_value = PyNativeAlgo::PyBoost::OptionalToValue(axis);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, axis_value, cast_keep_dims, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, axis_value, cast_keep_dims, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MeanExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MeanExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MeanExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MeanExt_Base(prim, args[1]);
}

class MeanExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MeanExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MeanExtPrimAdapter() = default;
   std::string name() override { return "MeanExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MeanExt", false, true);
     return Pyboost_MeanExt_Base(prim::kPrimMeanExt, args);
   }
};


py::object Pyboost_Min_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Min start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMin.signatures_;
    static Converter converter(&ops::gMin);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Min start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Min, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Min end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Min end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Min(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Min_Base(prim, args[1]);
}

class MinPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MinPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MinPrimAdapter() = default;
   std::string name() override { return "Min"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Min", false, true);
     return Pyboost_Min_Base(prim::kPrimMin, args);
   }
};


py::object Pyboost_Minimum_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Minimum start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMinimum.signatures_;
    static Converter converter(&ops::gMinimum);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Minimum start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Minimum, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Minimum end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Minimum end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Minimum(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Minimum_Base(prim, args[1]);
}

class MinimumPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MinimumPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MinimumPrimAdapter() = default;
   std::string name() override { return "Minimum"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Minimum", false, true);
     return Pyboost_Minimum_Base(prim::kPrimMinimum, args);
   }
};


py::object Pyboost_Mul_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Mul start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMul.signatures_;
    static Converter converter(&ops::gMul);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Mul start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Mul, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Mul end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Mul end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Mul(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Mul_Base(prim, args[1]);
}

class MulPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MulPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MulPrimAdapter() = default;
   std::string name() override { return "Mul"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Mul", false, true);
     return Pyboost_Mul_Base(prim::kPrimMul, args);
   }
};


py::object Pyboost_Mv_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Mv start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMv.signatures_;
    static Converter converter(&ops::gMv);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto vec = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, vec](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Mv start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto vec_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(vec, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Mv, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_vec_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, vec_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_vec_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_vec_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_vec_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Mv end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Mv end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Mv(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Mv_Base(prim, args[1]);
}

class MvPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MvPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MvPrimAdapter() = default;
   std::string name() override { return "Mv"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Mv", false, true);
     return Pyboost_Mv_Base(prim::kPrimMv, args);
   }
};


py::object Pyboost_Neg_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Neg start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNeg.signatures_;
    static Converter converter(&ops::gNeg);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Neg start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Neg, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Neg end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Neg end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Neg(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Neg_Base(prim, args[1]);
}

class NegPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NegPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NegPrimAdapter() = default;
   std::string name() override { return "Neg"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Neg", false, true);
     return Pyboost_Neg_Base(prim::kPrimNeg, args);
   }
};


py::object Pyboost_NonZeroExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NonZeroExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNonZeroExt.signatures_;
    static Converter converter(&ops::gNonZeroExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NonZeroExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NonZeroExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NonZeroExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NonZeroExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NonZeroExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NonZeroExt_Base(prim, args[1]);
}

class NonZeroExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NonZeroExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NonZeroExtPrimAdapter() = default;
   std::string name() override { return "NonZeroExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NonZeroExt", false, true);
     return Pyboost_NonZeroExt_Base(prim::kPrimNonZeroExt, args);
   }
};


py::object Pyboost_NonZero_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NonZero start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNonZero.signatures_;
    static Converter converter(&ops::gNonZero);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NonZero start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NonZero, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NonZero end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NonZero end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NonZero(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NonZero_Base(prim, args[1]);
}

class NonZeroPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NonZeroPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NonZeroPrimAdapter() = default;
   std::string name() override { return "NonZero"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NonZero", false, true);
     return Pyboost_NonZero_Base(prim::kPrimNonZero, args);
   }
};


py::object Pyboost_Norm_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Norm start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNorm.signatures_;
    static Converter converter(&ops::gNorm);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto ord = converter.ToScalarOptional(args, kIndex1);
    auto dim = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto keepdim = converter.ToBool(args, kIndex3);
    auto dtype = converter.ToDtypeOptional(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, ord, dim, keepdim, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Norm start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Norm, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_ord, cast_dim, cast_keepdim, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, ord, dim, keepdim, dtype);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_ord, cast_dim, cast_keepdim, cast_dtype);
          auto ord_value = PyNativeAlgo::PyBoost::OptionalToValue(ord);
          auto dim_value = PyNativeAlgo::PyBoost::OptionalToValue(dim);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, ord_value, dim_value, cast_keepdim, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, ord_value, dim_value, cast_keepdim, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Norm end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Norm end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Norm(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Norm_Base(prim, args[1]);
}

class NormPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NormPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NormPrimAdapter() = default;
   std::string name() override { return "Norm"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Norm", false, true);
     return Pyboost_Norm_Base(prim::kPrimNorm, args);
   }
};


py::object Pyboost_NormalFloatFloat_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NormalFloatFloat start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNormalFloatFloat.signatures_;
    static Converter converter(&ops::gNormalFloatFloat);
    converter.Parse(args);
    auto mean = converter.ToFloat(args, kIndex0);
    auto std = converter.ToFloat(args, kIndex1);
    auto size = converter.ToIntList<py::tuple>(args, kIndex2);
    auto seed = converter.ToTensor(args, kIndex3);
    auto offset = converter.ToTensor(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [mean, std, size, seed, offset](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalFloatFloat start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NormalFloatFloat, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_mean, cast_std, cast_size, cast_seed_tensor, cast_offset_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, mean, std, size, seed_tensor, offset_tensor);

          // Run op
          (void)op->Call(cast_mean, cast_std, cast_size, cast_seed_tensor, cast_offset_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_mean, cast_std, cast_size, cast_seed_tensor, cast_offset_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_mean, cast_std, cast_size, cast_seed_tensor, cast_offset_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalFloatFloat end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NormalFloatFloat end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NormalFloatFloat(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NormalFloatFloat_Base(prim, args[1]);
}

class NormalFloatFloatPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NormalFloatFloatPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NormalFloatFloatPrimAdapter() = default;
   std::string name() override { return "NormalFloatFloat"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NormalFloatFloat", false, true);
     return Pyboost_NormalFloatFloat_Base(prim::kPrimNormalFloatFloat, args);
   }
};


py::object Pyboost_NormalFloatTensor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NormalFloatTensor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNormalFloatTensor.signatures_;
    static Converter converter(&ops::gNormalFloatTensor);
    converter.Parse(args);
    auto mean = converter.ToFloat(args, kIndex0);
    auto std = converter.ToTensor(args, kIndex1);
    auto seed = converter.ToTensor(args, kIndex2);
    auto offset = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [mean, std, seed, offset](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalFloatTensor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto std_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(std, true, op_run_info->requires_grad);
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NormalFloatTensor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_mean, cast_std_tensor, cast_seed_tensor, cast_offset_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, mean, std_tensor, seed_tensor, offset_tensor);

          // Run op
          (void)op->Call(cast_mean, cast_std_tensor, cast_seed_tensor, cast_offset_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_mean, cast_std_tensor, cast_seed_tensor, cast_offset_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_mean, cast_std_tensor, cast_seed_tensor, cast_offset_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalFloatTensor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NormalFloatTensor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NormalFloatTensor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NormalFloatTensor_Base(prim, args[1]);
}

class NormalFloatTensorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NormalFloatTensorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NormalFloatTensorPrimAdapter() = default;
   std::string name() override { return "NormalFloatTensor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NormalFloatTensor", false, true);
     return Pyboost_NormalFloatTensor_Base(prim::kPrimNormalFloatTensor, args);
   }
};


py::object Pyboost_NormalTensorFloat_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NormalTensorFloat start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNormalTensorFloat.signatures_;
    static Converter converter(&ops::gNormalTensorFloat);
    converter.Parse(args);
    auto mean = converter.ToTensor(args, kIndex0);
    auto std = converter.ToFloat(args, kIndex1);
    auto seed = converter.ToTensor(args, kIndex2);
    auto offset = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [mean, std, seed, offset](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalTensorFloat start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mean, true, op_run_info->requires_grad);
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NormalTensorFloat, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_mean_tensor, cast_std, cast_seed_tensor, cast_offset_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, mean_tensor, std, seed_tensor, offset_tensor);

          // Run op
          (void)op->Call(cast_mean_tensor, cast_std, cast_seed_tensor, cast_offset_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_mean_tensor, cast_std, cast_seed_tensor, cast_offset_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_mean_tensor, cast_std, cast_seed_tensor, cast_offset_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalTensorFloat end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NormalTensorFloat end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NormalTensorFloat(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NormalTensorFloat_Base(prim, args[1]);
}

class NormalTensorFloatPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NormalTensorFloatPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NormalTensorFloatPrimAdapter() = default;
   std::string name() override { return "NormalTensorFloat"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NormalTensorFloat", false, true);
     return Pyboost_NormalTensorFloat_Base(prim::kPrimNormalTensorFloat, args);
   }
};


py::object Pyboost_NormalTensorTensor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NormalTensorTensor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNormalTensorTensor.signatures_;
    static Converter converter(&ops::gNormalTensorTensor);
    converter.Parse(args);
    auto mean = converter.ToTensor(args, kIndex0);
    auto std = converter.ToTensor(args, kIndex1);
    auto seed = converter.ToTensor(args, kIndex2);
    auto offset = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [mean, std, seed, offset](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalTensorTensor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto mean_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(mean, true, op_run_info->requires_grad);
          auto std_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(std, true, op_run_info->requires_grad);
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NormalTensorTensor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_mean_tensor, cast_std_tensor, cast_seed_tensor, cast_offset_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, mean_tensor, std_tensor, seed_tensor, offset_tensor);

          // Run op
          (void)op->Call(cast_mean_tensor, cast_std_tensor, cast_seed_tensor, cast_offset_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_mean_tensor, cast_std_tensor, cast_seed_tensor, cast_offset_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_mean_tensor, cast_std_tensor, cast_seed_tensor, cast_offset_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NormalTensorTensor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NormalTensorTensor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NormalTensorTensor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NormalTensorTensor_Base(prim, args[1]);
}

class NormalTensorTensorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NormalTensorTensorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NormalTensorTensorPrimAdapter() = default;
   std::string name() override { return "NormalTensorTensor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NormalTensorTensor", false, true);
     return Pyboost_NormalTensorTensor_Base(prim::kPrimNormalTensorTensor, args);
   }
};


py::object Pyboost_NotEqual_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_NotEqual start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gNotEqual.signatures_;
    static Converter converter(&ops::gNotEqual);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_NotEqual start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(NotEqual, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_NotEqual end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_NotEqual end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_NotEqual(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_NotEqual_Base(prim, args[1]);
}

class NotEqualPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   NotEqualPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~NotEqualPrimAdapter() = default;
   std::string name() override { return "NotEqual"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "NotEqual", false, true);
     return Pyboost_NotEqual_Base(prim::kPrimNotEqual, args);
   }
};


py::object Pyboost_OneHotExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_OneHotExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gOneHotExt.signatures_;
    static Converter converter(&ops::gOneHotExt);
    converter.Parse(args);
    auto tensor = converter.ToTensor(args, kIndex0);
    auto num_classes = converter.ToInt(args, kIndex1);
    auto on_value = converter.ToTensor(args, kIndex2);
    auto off_value = converter.ToTensor(args, kIndex3);
    auto axis = converter.ToInt(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [tensor, num_classes, on_value, off_value, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_OneHotExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto tensor_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(tensor, true, op_run_info->requires_grad);
          auto on_value_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(on_value, true, op_run_info->requires_grad);
          auto off_value_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(off_value, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(OneHotExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_tensor_tensor, cast_num_classes, cast_on_value_tensor, cast_off_value_tensor, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensor_tensor, num_classes, on_value_tensor, off_value_tensor, axis);

          // Run op
          (void)op->Call(cast_tensor_tensor, cast_num_classes, cast_on_value_tensor, cast_off_value_tensor, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensor_tensor, cast_num_classes, cast_on_value_tensor, cast_off_value_tensor, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensor_tensor, cast_num_classes, cast_on_value_tensor, cast_off_value_tensor, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_OneHotExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_OneHotExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_OneHotExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_OneHotExt_Base(prim, args[1]);
}

class OneHotExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   OneHotExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~OneHotExtPrimAdapter() = default;
   std::string name() override { return "OneHotExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "OneHotExt", false, true);
     return Pyboost_OneHotExt_Base(prim::kPrimOneHotExt, args);
   }
};


py::object Pyboost_OnesLikeExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_OnesLikeExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gOnesLikeExt.signatures_;
    static Converter converter(&ops::gOnesLikeExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dtype = converter.ToDtypeOptional(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_OnesLikeExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(OnesLikeExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dtype);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_OnesLikeExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_OnesLikeExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_OnesLikeExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_OnesLikeExt_Base(prim, args[1]);
}

class OnesLikeExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   OnesLikeExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~OnesLikeExtPrimAdapter() = default;
   std::string name() override { return "OnesLikeExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "OnesLikeExt", false, true);
     return Pyboost_OnesLikeExt_Base(prim::kPrimOnesLikeExt, args);
   }
};


py::object Pyboost_Ones_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Ones start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gOnes.signatures_;
    static Converter converter(&ops::gOnes);
    converter.Parse(args);
    auto shape = converter.ToIntList<py::tuple>(args, kIndex0);
    auto dtype = converter.ToDtypeOptional(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [shape, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Ones start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(Ones, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_shape, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, shape, dtype);

          // Run op
          (void)op->Call(cast_shape, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_shape, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_shape, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Ones end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Ones end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Ones(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Ones_Base(prim, args[1]);
}

class OnesPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   OnesPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~OnesPrimAdapter() = default;
   std::string name() override { return "Ones"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Ones", false, true);
     return Pyboost_Ones_Base(prim::kPrimOnes, args);
   }
};


py::object Pyboost_Pow_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Pow start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gPow.signatures_;
    static Converter converter(&ops::gPow);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto exponent = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, exponent](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Pow start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto exponent_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(exponent, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Pow, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_exponent_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, exponent_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_exponent_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_exponent_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_exponent_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Pow end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Pow end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Pow(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Pow_Base(prim, args[1]);
}

class PowPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   PowPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~PowPrimAdapter() = default;
   std::string name() override { return "Pow"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Pow", false, true);
     return Pyboost_Pow_Base(prim::kPrimPow, args);
   }
};


py::object Pyboost_ProdExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ProdExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gProdExt.signatures_;
    static Converter converter(&ops::gProdExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToIntOptional(args, kIndex1);
    auto keep_dims = converter.ToBool(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis, keep_dims, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ProdExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ProdExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis, cast_keep_dims, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis, keep_dims, dtype);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis, cast_keep_dims, cast_dtype);
          auto axis_value = PyNativeAlgo::PyBoost::OptionalToValue(axis);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, axis_value, cast_keep_dims, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, axis_value, cast_keep_dims, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ProdExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ProdExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ProdExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ProdExt_Base(prim, args[1]);
}

class ProdExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ProdExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ProdExtPrimAdapter() = default;
   std::string name() override { return "ProdExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ProdExt", false, true);
     return Pyboost_ProdExt_Base(prim::kPrimProdExt, args);
   }
};


py::object Pyboost_RandExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RandExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRandExt.signatures_;
    static Converter converter(&ops::gRandExt);
    converter.Parse(args);
    auto shape = converter.ToIntList<py::tuple>(args, kIndex0);
    auto seed = converter.ToTensor(args, kIndex1);
    auto offset = converter.ToTensor(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [shape, seed, offset, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RandExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RandExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_shape, cast_seed_tensor, cast_offset_tensor, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, shape, seed_tensor, offset_tensor, dtype);

          // Run op
          (void)op->Call(cast_shape, cast_seed_tensor, cast_offset_tensor, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_shape, cast_seed_tensor, cast_offset_tensor, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_shape, cast_seed_tensor, cast_offset_tensor, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RandExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RandExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RandExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RandExt_Base(prim, args[1]);
}

class RandExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RandExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RandExtPrimAdapter() = default;
   std::string name() override { return "RandExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RandExt", false, true);
     return Pyboost_RandExt_Base(prim::kPrimRandExt, args);
   }
};


py::object Pyboost_RandLikeExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RandLikeExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRandLikeExt.signatures_;
    static Converter converter(&ops::gRandLikeExt);
    converter.Parse(args);
    auto tensor = converter.ToTensor(args, kIndex0);
    auto seed = converter.ToTensor(args, kIndex1);
    auto offset = converter.ToTensor(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [tensor, seed, offset, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RandLikeExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto tensor_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(tensor, true, op_run_info->requires_grad);
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RandLikeExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_tensor_tensor, cast_seed_tensor, cast_offset_tensor, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensor_tensor, seed_tensor, offset_tensor, dtype);

          // Run op
          (void)op->Call(cast_tensor_tensor, cast_seed_tensor, cast_offset_tensor, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensor_tensor, cast_seed_tensor, cast_offset_tensor, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensor_tensor, cast_seed_tensor, cast_offset_tensor, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RandLikeExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RandLikeExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RandLikeExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RandLikeExt_Base(prim, args[1]);
}

class RandLikeExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RandLikeExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RandLikeExtPrimAdapter() = default;
   std::string name() override { return "RandLikeExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RandLikeExt", false, true);
     return Pyboost_RandLikeExt_Base(prim::kPrimRandLikeExt, args);
   }
};


py::object Pyboost_Reciprocal_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Reciprocal start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReciprocal.signatures_;
    static Converter converter(&ops::gReciprocal);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Reciprocal start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Reciprocal, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor);

          // Run op
          (void)op->Call(cast_x_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Reciprocal end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Reciprocal end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Reciprocal(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Reciprocal_Base(prim, args[1]);
}

class ReciprocalPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReciprocalPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReciprocalPrimAdapter() = default;
   std::string name() override { return "Reciprocal"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Reciprocal", false, true);
     return Pyboost_Reciprocal_Base(prim::kPrimReciprocal, args);
   }
};


py::object Pyboost_ReduceAll_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReduceAll start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReduceAll.signatures_;
    static Converter converter(&ops::gReduceAll);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto keep_dims = converter.ToBool(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis, keep_dims](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReduceAll start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReduceAll, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis, cast_keep_dims] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis, keep_dims);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis, cast_keep_dims);
          auto axis_value = PyNativeAlgo::PyBoost::OptionalToValue(axis);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, axis_value, cast_keep_dims});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, axis_value, cast_keep_dims});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReduceAll end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReduceAll end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReduceAll(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReduceAll_Base(prim, args[1]);
}

class ReduceAllPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReduceAllPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReduceAllPrimAdapter() = default;
   std::string name() override { return "ReduceAll"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReduceAll", false, true);
     return Pyboost_ReduceAll_Base(prim::kPrimReduceAll, args);
   }
};


py::object Pyboost_ReduceAny_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReduceAny start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReduceAny.signatures_;
    static Converter converter(&ops::gReduceAny);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToIntList<py::tuple>(args, kIndex1);
    auto keep_dims = converter.ToBool(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, axis, keep_dims](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReduceAny start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReduceAny, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_axis, cast_keep_dims] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, axis, keep_dims);

          // Run op
          (void)op->Call(cast_x_tensor, cast_axis, cast_keep_dims);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_axis, cast_keep_dims});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_axis, cast_keep_dims});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReduceAny end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReduceAny end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReduceAny(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReduceAny_Base(prim, args[1]);
}

class ReduceAnyPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReduceAnyPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReduceAnyPrimAdapter() = default;
   std::string name() override { return "ReduceAny"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReduceAny", false, true);
     return Pyboost_ReduceAny_Base(prim::kPrimReduceAny, args);
   }
};


py::object Pyboost_ReflectionPad1DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad1DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReflectionPad1DGrad.signatures_;
    static Converter converter(&ops::gReflectionPad1DGrad);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad1DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReflectionPad1DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, padding);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad1DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad1DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReflectionPad1DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReflectionPad1DGrad_Base(prim, args[1]);
}

class ReflectionPad1DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReflectionPad1DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReflectionPad1DGradPrimAdapter() = default;
   std::string name() override { return "ReflectionPad1DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReflectionPad1DGrad", false, true);
     return Pyboost_ReflectionPad1DGrad_Base(prim::kPrimReflectionPad1DGrad, args);
   }
};


py::object Pyboost_ReflectionPad1D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad1D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReflectionPad1D.signatures_;
    static Converter converter(&ops::gReflectionPad1D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad1D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReflectionPad1D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad1D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad1D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReflectionPad1D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReflectionPad1D_Base(prim, args[1]);
}

class ReflectionPad1DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReflectionPad1DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReflectionPad1DPrimAdapter() = default;
   std::string name() override { return "ReflectionPad1D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReflectionPad1D", false, true);
     return Pyboost_ReflectionPad1D_Base(prim::kPrimReflectionPad1D, args);
   }
};


py::object Pyboost_ReflectionPad2DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad2DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReflectionPad2DGrad.signatures_;
    static Converter converter(&ops::gReflectionPad2DGrad);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad2DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReflectionPad2DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, padding);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad2DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad2DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReflectionPad2DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReflectionPad2DGrad_Base(prim, args[1]);
}

class ReflectionPad2DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReflectionPad2DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReflectionPad2DGradPrimAdapter() = default;
   std::string name() override { return "ReflectionPad2DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReflectionPad2DGrad", false, true);
     return Pyboost_ReflectionPad2DGrad_Base(prim::kPrimReflectionPad2DGrad, args);
   }
};


py::object Pyboost_ReflectionPad2D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad2D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReflectionPad2D.signatures_;
    static Converter converter(&ops::gReflectionPad2D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad2D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReflectionPad2D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad2D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad2D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReflectionPad2D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReflectionPad2D_Base(prim, args[1]);
}

class ReflectionPad2DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReflectionPad2DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReflectionPad2DPrimAdapter() = default;
   std::string name() override { return "ReflectionPad2D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReflectionPad2D", false, true);
     return Pyboost_ReflectionPad2D_Base(prim::kPrimReflectionPad2D, args);
   }
};


py::object Pyboost_ReflectionPad3DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad3DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReflectionPad3DGrad.signatures_;
    static Converter converter(&ops::gReflectionPad3DGrad);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad3DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReflectionPad3DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, padding);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad3DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad3DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReflectionPad3DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReflectionPad3DGrad_Base(prim, args[1]);
}

class ReflectionPad3DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReflectionPad3DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReflectionPad3DGradPrimAdapter() = default;
   std::string name() override { return "ReflectionPad3DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReflectionPad3DGrad", false, true);
     return Pyboost_ReflectionPad3DGrad_Base(prim::kPrimReflectionPad3DGrad, args);
   }
};


py::object Pyboost_ReflectionPad3D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad3D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReflectionPad3D.signatures_;
    static Converter converter(&ops::gReflectionPad3D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad3D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReflectionPad3D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReflectionPad3D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReflectionPad3D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReflectionPad3D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReflectionPad3D_Base(prim, args[1]);
}

class ReflectionPad3DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReflectionPad3DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReflectionPad3DPrimAdapter() = default;
   std::string name() override { return "ReflectionPad3D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReflectionPad3D", false, true);
     return Pyboost_ReflectionPad3D_Base(prim::kPrimReflectionPad3D, args);
   }
};


py::object Pyboost_ReluGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReluGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReluGrad.signatures_;
    static Converter converter(&ops::gReluGrad);
    converter.Parse(args);
    auto y_backprop = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [y_backprop, x](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReluGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto y_backprop_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y_backprop, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReluGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_y_backprop_tensor, cast_x_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, y_backprop_tensor, x_tensor);

          // Run op
          (void)op->Call(cast_y_backprop_tensor, cast_x_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_y_backprop_tensor, cast_x_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_y_backprop_tensor, cast_x_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReluGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReluGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReluGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReluGrad_Base(prim, args[1]);
}

class ReluGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReluGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReluGradPrimAdapter() = default;
   std::string name() override { return "ReluGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReluGrad", false, true);
     return Pyboost_ReluGrad_Base(prim::kPrimReluGrad, args);
   }
};


py::object Pyboost_ReLU_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReLU start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReLU.signatures_;
    static Converter converter(&ops::gReLU);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReLU start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReLU, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReLU end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReLU end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReLU(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReLU_Base(prim, args[1]);
}

class ReLUPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReLUPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReLUPrimAdapter() = default;
   std::string name() override { return "ReLU"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReLU", false, true);
     return Pyboost_ReLU_Base(prim::kPrimReLU, args);
   }
};


py::object Pyboost_RepeatInterleaveGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RepeatInterleaveGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRepeatInterleaveGrad.signatures_;
    static Converter converter(&ops::gRepeatInterleaveGrad);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto repeats = converter.ToTensor(args, kIndex1);
    auto dim = converter.ToInt(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, repeats, dim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RepeatInterleaveGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto repeats_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(repeats, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RepeatInterleaveGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_repeats_tensor, cast_dim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, repeats_tensor, dim);

          // Run op
          (void)op->Call(cast_input_tensor, cast_repeats_tensor, cast_dim);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_repeats_tensor, cast_dim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_repeats_tensor, cast_dim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RepeatInterleaveGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RepeatInterleaveGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RepeatInterleaveGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RepeatInterleaveGrad_Base(prim, args[1]);
}

class RepeatInterleaveGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RepeatInterleaveGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RepeatInterleaveGradPrimAdapter() = default;
   std::string name() override { return "RepeatInterleaveGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RepeatInterleaveGrad", false, true);
     return Pyboost_RepeatInterleaveGrad_Base(prim::kPrimRepeatInterleaveGrad, args);
   }
};


py::object Pyboost_RepeatInterleaveInt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RepeatInterleaveInt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRepeatInterleaveInt.signatures_;
    static Converter converter(&ops::gRepeatInterleaveInt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto repeats = converter.ToInt(args, kIndex1);
    auto dim = converter.ToIntOptional(args, kIndex2);
    auto output_size = converter.ToIntOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, repeats, dim, output_size](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RepeatInterleaveInt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RepeatInterleaveInt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_repeats, cast_dim, cast_output_size] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, repeats, dim, output_size);

          // Run op
          (void)op->Call(cast_input_tensor, cast_repeats, cast_dim, cast_output_size);
          auto dim_value = PyNativeAlgo::PyBoost::OptionalToValue(dim);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_repeats, dim_value, output_size_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_repeats, dim_value, output_size_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RepeatInterleaveInt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RepeatInterleaveInt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RepeatInterleaveInt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RepeatInterleaveInt_Base(prim, args[1]);
}

class RepeatInterleaveIntPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RepeatInterleaveIntPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RepeatInterleaveIntPrimAdapter() = default;
   std::string name() override { return "RepeatInterleaveInt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RepeatInterleaveInt", false, true);
     return Pyboost_RepeatInterleaveInt_Base(prim::kPrimRepeatInterleaveInt, args);
   }
};


py::object Pyboost_RepeatInterleaveTensor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RepeatInterleaveTensor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRepeatInterleaveTensor.signatures_;
    static Converter converter(&ops::gRepeatInterleaveTensor);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto repeats = converter.ToTensor(args, kIndex1);
    auto dim = converter.ToIntOptional(args, kIndex2);
    auto output_size = converter.ToIntOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, repeats, dim, output_size](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RepeatInterleaveTensor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto repeats_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(repeats, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RepeatInterleaveTensor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_repeats_tensor, cast_dim, cast_output_size] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, repeats_tensor, dim, output_size);

          // Run op
          (void)op->Call(cast_input_tensor, cast_repeats_tensor, cast_dim, cast_output_size);
          auto dim_value = PyNativeAlgo::PyBoost::OptionalToValue(dim);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_repeats_tensor, dim_value, output_size_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_repeats_tensor, dim_value, output_size_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RepeatInterleaveTensor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RepeatInterleaveTensor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RepeatInterleaveTensor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RepeatInterleaveTensor_Base(prim, args[1]);
}

class RepeatInterleaveTensorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RepeatInterleaveTensorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RepeatInterleaveTensorPrimAdapter() = default;
   std::string name() override { return "RepeatInterleaveTensor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RepeatInterleaveTensor", false, true);
     return Pyboost_RepeatInterleaveTensor_Base(prim::kPrimRepeatInterleaveTensor, args);
   }
};


py::object Pyboost_ReplicationPad1DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad1DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReplicationPad1DGrad.signatures_;
    static Converter converter(&ops::gReplicationPad1DGrad);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad1DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReplicationPad1DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, padding);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad1DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad1DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReplicationPad1DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReplicationPad1DGrad_Base(prim, args[1]);
}

class ReplicationPad1DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReplicationPad1DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReplicationPad1DGradPrimAdapter() = default;
   std::string name() override { return "ReplicationPad1DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReplicationPad1DGrad", false, true);
     return Pyboost_ReplicationPad1DGrad_Base(prim::kPrimReplicationPad1DGrad, args);
   }
};


py::object Pyboost_ReplicationPad1D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad1D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReplicationPad1D.signatures_;
    static Converter converter(&ops::gReplicationPad1D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad1D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReplicationPad1D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad1D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad1D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReplicationPad1D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReplicationPad1D_Base(prim, args[1]);
}

class ReplicationPad1DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReplicationPad1DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReplicationPad1DPrimAdapter() = default;
   std::string name() override { return "ReplicationPad1D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReplicationPad1D", false, true);
     return Pyboost_ReplicationPad1D_Base(prim::kPrimReplicationPad1D, args);
   }
};


py::object Pyboost_ReplicationPad2DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad2DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReplicationPad2DGrad.signatures_;
    static Converter converter(&ops::gReplicationPad2DGrad);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad2DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReplicationPad2DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, padding);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad2DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad2DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReplicationPad2DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReplicationPad2DGrad_Base(prim, args[1]);
}

class ReplicationPad2DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReplicationPad2DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReplicationPad2DGradPrimAdapter() = default;
   std::string name() override { return "ReplicationPad2DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReplicationPad2DGrad", false, true);
     return Pyboost_ReplicationPad2DGrad_Base(prim::kPrimReplicationPad2DGrad, args);
   }
};


py::object Pyboost_ReplicationPad2D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad2D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReplicationPad2D.signatures_;
    static Converter converter(&ops::gReplicationPad2D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad2D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReplicationPad2D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad2D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad2D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReplicationPad2D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReplicationPad2D_Base(prim, args[1]);
}

class ReplicationPad2DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReplicationPad2DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReplicationPad2DPrimAdapter() = default;
   std::string name() override { return "ReplicationPad2D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReplicationPad2D", false, true);
     return Pyboost_ReplicationPad2D_Base(prim::kPrimReplicationPad2D, args);
   }
};


py::object Pyboost_ReplicationPad3DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad3DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReplicationPad3DGrad.signatures_;
    static Converter converter(&ops::gReplicationPad3DGrad);
    converter.Parse(args);
    auto grad_output = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [grad_output, input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad3DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto grad_output_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(grad_output, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReplicationPad3DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_grad_output_tensor, cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, grad_output_tensor, input_tensor, padding);

          // Run op
          (void)op->Call(cast_grad_output_tensor, cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_grad_output_tensor, cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_grad_output_tensor, cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad3DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad3DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReplicationPad3DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReplicationPad3DGrad_Base(prim, args[1]);
}

class ReplicationPad3DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReplicationPad3DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReplicationPad3DGradPrimAdapter() = default;
   std::string name() override { return "ReplicationPad3DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReplicationPad3DGrad", false, true);
     return Pyboost_ReplicationPad3DGrad_Base(prim::kPrimReplicationPad3DGrad, args);
   }
};


py::object Pyboost_ReplicationPad3D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad3D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReplicationPad3D.signatures_;
    static Converter converter(&ops::gReplicationPad3D);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto padding = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, padding](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad3D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReplicationPad3D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_padding] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, padding);

          // Run op
          (void)op->Call(cast_input_tensor, cast_padding);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_padding});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_padding});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReplicationPad3D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReplicationPad3D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReplicationPad3D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReplicationPad3D_Base(prim, args[1]);
}

class ReplicationPad3DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReplicationPad3DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReplicationPad3DPrimAdapter() = default;
   std::string name() override { return "ReplicationPad3D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReplicationPad3D", false, true);
     return Pyboost_ReplicationPad3D_Base(prim::kPrimReplicationPad3D, args);
   }
};


py::object Pyboost_Reshape_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Reshape start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReshape.signatures_;
    static Converter converter(&ops::gReshape);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto shape = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, shape](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Reshape start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Reshape, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_shape] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, shape);

          // Run op
          (void)op->Call(cast_input_tensor, cast_shape);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_shape});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_shape});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Reshape end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Reshape end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Reshape(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Reshape_Base(prim, args[1]);
}

class ReshapePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReshapePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReshapePrimAdapter() = default;
   std::string name() override { return "Reshape"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Reshape", false, true);
     return Pyboost_Reshape_Base(prim::kPrimReshape, args);
   }
};


py::object Pyboost_ReverseV2_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ReverseV2 start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gReverseV2.signatures_;
    static Converter converter(&ops::gReverseV2);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReverseV2 start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ReverseV2, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ReverseV2 end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ReverseV2 end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ReverseV2(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ReverseV2_Base(prim, args[1]);
}

class ReverseV2PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ReverseV2PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ReverseV2PrimAdapter() = default;
   std::string name() override { return "ReverseV2"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ReverseV2", false, true);
     return Pyboost_ReverseV2_Base(prim::kPrimReverseV2, args);
   }
};


py::object Pyboost_RmsNormGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RmsNormGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRmsNormGrad.signatures_;
    static Converter converter(&ops::gRmsNormGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);
    auto rstd = converter.ToTensor(args, kIndex2);
    auto gamma = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, x, rstd, gamma](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RmsNormGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto rstd_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(rstd, true, op_run_info->requires_grad);
          auto gamma_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(gamma, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RmsNormGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_x_tensor, cast_rstd_tensor, cast_gamma_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, x_tensor, rstd_tensor, gamma_tensor);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_x_tensor, cast_rstd_tensor, cast_gamma_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_x_tensor, cast_rstd_tensor, cast_gamma_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_x_tensor, cast_rstd_tensor, cast_gamma_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RmsNormGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RmsNormGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RmsNormGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RmsNormGrad_Base(prim, args[1]);
}

class RmsNormGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RmsNormGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RmsNormGradPrimAdapter() = default;
   std::string name() override { return "RmsNormGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RmsNormGrad", false, true);
     return Pyboost_RmsNormGrad_Base(prim::kPrimRmsNormGrad, args);
   }
};


py::object Pyboost_RmsNorm_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_RmsNorm start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRmsNorm.signatures_;
    static Converter converter(&ops::gRmsNorm);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto gamma = converter.ToTensor(args, kIndex1);
    auto epsilon = converter.ToFloat(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, gamma, epsilon](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_RmsNorm start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto gamma_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(gamma, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(RmsNorm, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_gamma_tensor, cast_epsilon] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, gamma_tensor, epsilon);

          // Run op
          (void)op->Call(cast_x_tensor, cast_gamma_tensor, cast_epsilon);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_gamma_tensor, cast_epsilon});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_gamma_tensor, cast_epsilon});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_RmsNorm end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_RmsNorm end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_RmsNorm(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_RmsNorm_Base(prim, args[1]);
}

class RmsNormPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RmsNormPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RmsNormPrimAdapter() = default;
   std::string name() override { return "RmsNorm"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "RmsNorm", false, true);
     return Pyboost_RmsNorm_Base(prim::kPrimRmsNorm, args);
   }
};


py::object Pyboost_Rsqrt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Rsqrt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gRsqrt.signatures_;
    static Converter converter(&ops::gRsqrt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Rsqrt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Rsqrt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Rsqrt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Rsqrt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Rsqrt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Rsqrt_Base(prim, args[1]);
}

class RsqrtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   RsqrtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~RsqrtPrimAdapter() = default;
   std::string name() override { return "Rsqrt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Rsqrt", false, true);
     return Pyboost_Rsqrt_Base(prim::kPrimRsqrt, args);
   }
};


py::object Pyboost_ScatterAddExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ScatterAddExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gScatterAddExt.signatures_;
    static Converter converter(&ops::gScatterAddExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto index = converter.ToTensor(args, kIndex2);
    auto src = converter.ToTensor(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, index, src](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ScatterAddExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto index_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(index, true, op_run_info->requires_grad);
          auto src_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(src, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ScatterAddExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, index_tensor, src_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ScatterAddExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ScatterAddExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ScatterAddExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ScatterAddExt_Base(prim, args[1]);
}

class ScatterAddExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ScatterAddExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ScatterAddExtPrimAdapter() = default;
   std::string name() override { return "ScatterAddExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ScatterAddExt", false, true);
     return Pyboost_ScatterAddExt_Base(prim::kPrimScatterAddExt, args);
   }
};


py::object Pyboost_Scatter_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Scatter start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gScatter.signatures_;
    static Converter converter(&ops::gScatter);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto index = converter.ToTensor(args, kIndex2);
    auto src = converter.ToTensor(args, kIndex3);
    auto reduce = converter.ToInt(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, index, src, reduce](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Scatter start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto index_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(index, true, op_run_info->requires_grad);
          auto src_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(src, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Scatter, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor, cast_reduce] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, index_tensor, src_tensor, reduce);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor, cast_reduce);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor, cast_reduce});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dim, cast_index_tensor, cast_src_tensor, cast_reduce});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Scatter end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Scatter end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Scatter(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Scatter_Base(prim, args[1]);
}

class ScatterPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ScatterPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ScatterPrimAdapter() = default;
   std::string name() override { return "Scatter"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Scatter", false, true);
     return Pyboost_Scatter_Base(prim::kPrimScatter, args);
   }
};


py::object Pyboost_SearchSorted_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SearchSorted start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSearchSorted.signatures_;
    static Converter converter(&ops::gSearchSorted);
    converter.Parse(args);
    auto sorted_sequence = converter.ToTensor(args, kIndex0);
    auto values = converter.ToTensor(args, kIndex1);
    auto sorter = converter.ToTensorOptional(args, kIndex2);
    auto dtype = converter.ToDtype(args, kIndex3);
    auto right = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [sorted_sequence, values, sorter, dtype, right](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SearchSorted start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto sorted_sequence_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(sorted_sequence, true, op_run_info->requires_grad);
          auto values_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(values, true, op_run_info->requires_grad);
          auto sorter_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(sorter, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SearchSorted, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_sorted_sequence_tensor, cast_values_tensor, cast_sorter_optional, cast_dtype, cast_right] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, sorted_sequence_tensor, values_tensor, sorter_optional, dtype, right);

          // Run op
          (void)op->Call(cast_sorted_sequence_tensor, cast_values_tensor, cast_sorter_optional, cast_dtype, cast_right);
          auto sorter_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_sorter_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_sorted_sequence_tensor, cast_values_tensor, sorter_value, cast_dtype, cast_right});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_sorted_sequence_tensor, cast_values_tensor, sorter_value, cast_dtype, cast_right});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SearchSorted end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SearchSorted end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SearchSorted(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SearchSorted_Base(prim, args[1]);
}

class SearchSortedPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SearchSortedPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SearchSortedPrimAdapter() = default;
   std::string name() override { return "SearchSorted"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SearchSorted", false, true);
     return Pyboost_SearchSorted_Base(prim::kPrimSearchSorted, args);
   }
};


py::object Pyboost_Select_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Select start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSelect.signatures_;
    static Converter converter(&ops::gSelect);
    converter.Parse(args);
    auto condition = converter.ToTensor(args, kIndex0);
    auto input = converter.ToTensor(args, kIndex1);
    auto other = converter.ToTensor(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [condition, input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Select start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto condition_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(condition, true, op_run_info->requires_grad);
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Select, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_condition_tensor, cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, condition_tensor, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_condition_tensor, cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_condition_tensor, cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_condition_tensor, cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Select end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Select end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Select(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Select_Base(prim, args[1]);
}

class SelectPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SelectPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SelectPrimAdapter() = default;
   std::string name() override { return "Select"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Select", false, true);
     return Pyboost_Select_Base(prim::kPrimSelect, args);
   }
};


py::object Pyboost_SigmoidGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SigmoidGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSigmoidGrad.signatures_;
    static Converter converter(&ops::gSigmoidGrad);
    converter.Parse(args);
    auto y = converter.ToTensor(args, kIndex0);
    auto dy = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [y, dy](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SigmoidGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SigmoidGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_y_tensor, cast_dy_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, y_tensor, dy_tensor);

          // Run op
          (void)op->Call(cast_y_tensor, cast_dy_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_y_tensor, cast_dy_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_y_tensor, cast_dy_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SigmoidGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SigmoidGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SigmoidGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SigmoidGrad_Base(prim, args[1]);
}

class SigmoidGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SigmoidGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SigmoidGradPrimAdapter() = default;
   std::string name() override { return "SigmoidGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SigmoidGrad", false, true);
     return Pyboost_SigmoidGrad_Base(prim::kPrimSigmoidGrad, args);
   }
};


py::object Pyboost_Sigmoid_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Sigmoid start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSigmoid.signatures_;
    static Converter converter(&ops::gSigmoid);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sigmoid start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Sigmoid, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sigmoid end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Sigmoid end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Sigmoid(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Sigmoid_Base(prim, args[1]);
}

class SigmoidPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SigmoidPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SigmoidPrimAdapter() = default;
   std::string name() override { return "Sigmoid"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Sigmoid", false, true);
     return Pyboost_Sigmoid_Base(prim::kPrimSigmoid, args);
   }
};


py::object Pyboost_Sign_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Sign start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSign.signatures_;
    static Converter converter(&ops::gSign);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sign start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Sign, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sign end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Sign end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Sign(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Sign_Base(prim, args[1]);
}

class SignPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SignPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SignPrimAdapter() = default;
   std::string name() override { return "Sign"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Sign", false, true);
     return Pyboost_Sign_Base(prim::kPrimSign, args);
   }
};


py::object Pyboost_SiLUGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SiLUGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSiLUGrad.signatures_;
    static Converter converter(&ops::gSiLUGrad);
    converter.Parse(args);
    auto dout = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dout, x](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SiLUGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SiLUGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dout_tensor, cast_x_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dout_tensor, x_tensor);

          // Run op
          (void)op->Call(cast_dout_tensor, cast_x_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dout_tensor, cast_x_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dout_tensor, cast_x_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SiLUGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SiLUGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SiLUGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SiLUGrad_Base(prim, args[1]);
}

class SiLUGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SiLUGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SiLUGradPrimAdapter() = default;
   std::string name() override { return "SiLUGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SiLUGrad", false, true);
     return Pyboost_SiLUGrad_Base(prim::kPrimSiLUGrad, args);
   }
};


py::object Pyboost_SiLU_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SiLU start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSiLU.signatures_;
    static Converter converter(&ops::gSiLU);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SiLU start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SiLU, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SiLU end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SiLU end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SiLU(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SiLU_Base(prim, args[1]);
}

class SiLUPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SiLUPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SiLUPrimAdapter() = default;
   std::string name() override { return "SiLU"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SiLU", false, true);
     return Pyboost_SiLU_Base(prim::kPrimSiLU, args);
   }
};


py::object Pyboost_Sin_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Sin start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSin.signatures_;
    static Converter converter(&ops::gSin);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sin start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Sin, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sin end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Sin end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Sin(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Sin_Base(prim, args[1]);
}

class SinPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SinPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SinPrimAdapter() = default;
   std::string name() override { return "Sin"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Sin", false, true);
     return Pyboost_Sin_Base(prim::kPrimSin, args);
   }
};


py::object Pyboost_SliceExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SliceExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSliceExt.signatures_;
    static Converter converter(&ops::gSliceExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto start = converter.ToInt(args, kIndex2);
    auto end = converter.ToInt(args, kIndex3);
    auto step = converter.ToInt(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, start, end, step](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SliceExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SliceExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_start, cast_end, cast_step] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, start, end, step);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_start, cast_end, cast_step);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dim, cast_start, cast_end, cast_step});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dim, cast_start, cast_end, cast_step});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SliceExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SliceExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SliceExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SliceExt_Base(prim, args[1]);
}

class SliceExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SliceExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SliceExtPrimAdapter() = default;
   std::string name() override { return "SliceExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SliceExt", false, true);
     return Pyboost_SliceExt_Base(prim::kPrimSliceExt, args);
   }
};


py::object Pyboost_SoftmaxBackward_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SoftmaxBackward start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSoftmaxBackward.signatures_;
    static Converter converter(&ops::gSoftmaxBackward);
    converter.Parse(args);
    auto dout = converter.ToTensor(args, kIndex0);
    auto out = converter.ToTensor(args, kIndex1);
    auto dim = converter.ToInt(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dout, out, dim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SoftmaxBackward start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);
          auto out_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(out, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SoftmaxBackward, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dout_tensor, cast_out_tensor, cast_dim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dout_tensor, out_tensor, dim);

          // Run op
          (void)op->Call(cast_dout_tensor, cast_out_tensor, cast_dim);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dout_tensor, cast_out_tensor, cast_dim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dout_tensor, cast_out_tensor, cast_dim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SoftmaxBackward end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SoftmaxBackward end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SoftmaxBackward(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SoftmaxBackward_Base(prim, args[1]);
}

class SoftmaxBackwardPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SoftmaxBackwardPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SoftmaxBackwardPrimAdapter() = default;
   std::string name() override { return "SoftmaxBackward"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SoftmaxBackward", false, true);
     return Pyboost_SoftmaxBackward_Base(prim::kPrimSoftmaxBackward, args);
   }
};


py::object Pyboost_Softmax_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Softmax start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSoftmax.signatures_;
    static Converter converter(&ops::gSoftmax);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Softmax start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Softmax, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, axis);

          // Run op
          (void)op->Call(cast_input_tensor, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Softmax end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Softmax end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Softmax(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Softmax_Base(prim, args[1]);
}

class SoftmaxPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SoftmaxPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SoftmaxPrimAdapter() = default;
   std::string name() override { return "Softmax"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Softmax", false, true);
     return Pyboost_Softmax_Base(prim::kPrimSoftmax, args);
   }
};


py::object Pyboost_SoftplusExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SoftplusExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSoftplusExt.signatures_;
    static Converter converter(&ops::gSoftplusExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto beta = converter.ToScalar(args, kIndex1);
    auto threshold = converter.ToScalar(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, beta, threshold](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SoftplusExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SoftplusExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_beta, cast_threshold] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, beta, threshold);

          // Run op
          (void)op->Call(cast_input_tensor, cast_beta, cast_threshold);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_beta, cast_threshold});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_beta, cast_threshold});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SoftplusExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SoftplusExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SoftplusExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SoftplusExt_Base(prim, args[1]);
}

class SoftplusExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SoftplusExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SoftplusExtPrimAdapter() = default;
   std::string name() override { return "SoftplusExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SoftplusExt", false, true);
     return Pyboost_SoftplusExt_Base(prim::kPrimSoftplusExt, args);
   }
};


py::object Pyboost_SoftplusGradExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SoftplusGradExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSoftplusGradExt.signatures_;
    static Converter converter(&ops::gSoftplusGradExt);
    converter.Parse(args);
    auto dout = converter.ToTensor(args, kIndex0);
    auto x = converter.ToTensor(args, kIndex1);
    auto beta = converter.ToScalar(args, kIndex2);
    auto threshold = converter.ToScalar(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dout, x, beta, threshold](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SoftplusGradExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dout_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dout, true, op_run_info->requires_grad);
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SoftplusGradExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dout_tensor, cast_x_tensor, cast_beta, cast_threshold] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dout_tensor, x_tensor, beta, threshold);

          // Run op
          (void)op->Call(cast_dout_tensor, cast_x_tensor, cast_beta, cast_threshold);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dout_tensor, cast_x_tensor, cast_beta, cast_threshold});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dout_tensor, cast_x_tensor, cast_beta, cast_threshold});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SoftplusGradExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SoftplusGradExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SoftplusGradExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SoftplusGradExt_Base(prim, args[1]);
}

class SoftplusGradExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SoftplusGradExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SoftplusGradExtPrimAdapter() = default;
   std::string name() override { return "SoftplusGradExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SoftplusGradExt", false, true);
     return Pyboost_SoftplusGradExt_Base(prim::kPrimSoftplusGradExt, args);
   }
};


py::object Pyboost_SortExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SortExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSortExt.signatures_;
    static Converter converter(&ops::gSortExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);
    auto descending = converter.ToBool(args, kIndex2);
    auto stable = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, descending, stable](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SortExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SortExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_descending, cast_stable] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, descending, stable);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_descending, cast_stable);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dim, cast_descending, cast_stable});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dim, cast_descending, cast_stable});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SortExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SortExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SortExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SortExt_Base(prim, args[1]);
}

class SortExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SortExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SortExtPrimAdapter() = default;
   std::string name() override { return "SortExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SortExt", false, true);
     return Pyboost_SortExt_Base(prim::kPrimSortExt, args);
   }
};


py::object Pyboost_SplitTensor_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SplitTensor start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSplitTensor.signatures_;
    static Converter converter(&ops::gSplitTensor);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto split_int = converter.ToInt(args, kIndex1);
    auto axis = converter.ToInt(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, split_int, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SplitTensor start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SplitTensor, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_split_int, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, split_int, axis);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_split_int, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_split_int, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_split_int, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SplitTensor end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SplitTensor end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SplitTensor(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SplitTensor_Base(prim, args[1]);
}

class SplitTensorPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SplitTensorPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SplitTensorPrimAdapter() = default;
   std::string name() override { return "SplitTensor"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SplitTensor", false, true);
     return Pyboost_SplitTensor_Base(prim::kPrimSplitTensor, args);
   }
};


py::object Pyboost_SplitWithSize_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SplitWithSize start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSplitWithSize.signatures_;
    static Converter converter(&ops::gSplitWithSize);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto split_sections = converter.ToIntList<py::tuple>(args, kIndex1);
    auto axis = converter.ToInt(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, split_sections, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SplitWithSize start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SplitWithSize, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_split_sections, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, split_sections, axis);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_split_sections, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_split_sections, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_split_sections, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SplitWithSize end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SplitWithSize end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SplitWithSize(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SplitWithSize_Base(prim, args[1]);
}

class SplitWithSizePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SplitWithSizePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SplitWithSizePrimAdapter() = default;
   std::string name() override { return "SplitWithSize"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SplitWithSize", false, true);
     return Pyboost_SplitWithSize_Base(prim::kPrimSplitWithSize, args);
   }
};


py::object Pyboost_Sqrt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Sqrt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSqrt.signatures_;
    static Converter converter(&ops::gSqrt);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sqrt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Sqrt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor);

          // Run op
          (void)op->Call(cast_x_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sqrt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Sqrt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Sqrt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Sqrt_Base(prim, args[1]);
}

class SqrtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SqrtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SqrtPrimAdapter() = default;
   std::string name() override { return "Sqrt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Sqrt", false, true);
     return Pyboost_Sqrt_Base(prim::kPrimSqrt, args);
   }
};


py::object Pyboost_Square_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Square start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSquare.signatures_;
    static Converter converter(&ops::gSquare);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Square start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Square, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Square end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Square end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Square(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Square_Base(prim, args[1]);
}

class SquarePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SquarePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SquarePrimAdapter() = default;
   std::string name() override { return "Square"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Square", false, true);
     return Pyboost_Square_Base(prim::kPrimSquare, args);
   }
};


py::object Pyboost_StackExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_StackExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gStackExt.signatures_;
    static Converter converter(&ops::gStackExt);
    converter.Parse(args);
    auto tensors = converter.ToTensorList<py::tuple>(args, kIndex0);
    auto dim = converter.ToInt(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [tensors, dim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_StackExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto tensors_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(tensors, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(StackExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_tensors_tensor_list, cast_dim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensors_tensor_list, dim);

          // Run op
          (void)op->Call(cast_tensors_tensor_list, cast_dim);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensors_tensor_list, cast_dim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensors_tensor_list, cast_dim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_StackExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_StackExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_StackExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_StackExt_Base(prim, args[1]);
}

class StackExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   StackExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~StackExtPrimAdapter() = default;
   std::string name() override { return "StackExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "StackExt", false, true);
     return Pyboost_StackExt_Base(prim::kPrimStackExt, args);
   }
};


py::object Pyboost_SubExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SubExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSubExt.signatures_;
    static Converter converter(&ops::gSubExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);
    auto alpha = converter.ToScalar(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other, alpha](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SubExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SubExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}, {2}};
          auto [cast_input_tensor, cast_other_tensor, cast_alpha] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<2>(op_run_info, same_type_table, input_tensor, other_tensor, alpha);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor, cast_alpha);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor, cast_alpha});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor, cast_alpha});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SubExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SubExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SubExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SubExt_Base(prim, args[1]);
}

class SubExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SubExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SubExtPrimAdapter() = default;
   std::string name() override { return "SubExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SubExt", false, true);
     return Pyboost_SubExt_Base(prim::kPrimSubExt, args);
   }
};


py::object Pyboost_Sub_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Sub start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSub.signatures_;
    static Converter converter(&ops::gSub);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto other = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, other](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sub start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
          auto other_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(other, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Sub, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_input_tensor, cast_other_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, other_tensor);

          // Run op
          (void)op->Call(cast_input_tensor, cast_other_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_other_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_other_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Sub end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Sub end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Sub(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Sub_Base(prim, args[1]);
}

class SubPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SubPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SubPrimAdapter() = default;
   std::string name() override { return "Sub"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Sub", false, true);
     return Pyboost_Sub_Base(prim::kPrimSub, args);
   }
};


py::object Pyboost_SumExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_SumExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gSumExt.signatures_;
    static Converter converter(&ops::gSumExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dim = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto keepdim = converter.ToBool(args, kIndex2);
    auto dtype = converter.ToDtypeOptional(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dim, keepdim, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_SumExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(SumExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dim, cast_keepdim, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dim, keepdim, dtype);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dim, cast_keepdim, cast_dtype);
          auto dim_value = PyNativeAlgo::PyBoost::OptionalToValue(dim);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, dim_value, cast_keepdim, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, dim_value, cast_keepdim, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_SumExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_SumExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_SumExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_SumExt_Base(prim, args[1]);
}

class SumExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   SumExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~SumExtPrimAdapter() = default;
   std::string name() override { return "SumExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "SumExt", false, true);
     return Pyboost_SumExt_Base(prim::kPrimSumExt, args);
   }
};


py::object Pyboost_TanhGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_TanhGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gTanhGrad.signatures_;
    static Converter converter(&ops::gTanhGrad);
    converter.Parse(args);
    auto y = converter.ToTensor(args, kIndex0);
    auto dy = converter.ToTensor(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [y, dy](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_TanhGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto y_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(y, true, op_run_info->requires_grad);
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(TanhGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_y_tensor, cast_dy_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, y_tensor, dy_tensor);

          // Run op
          (void)op->Call(cast_y_tensor, cast_dy_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_y_tensor, cast_dy_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_y_tensor, cast_dy_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_TanhGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_TanhGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_TanhGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_TanhGrad_Base(prim, args[1]);
}

class TanhGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   TanhGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~TanhGradPrimAdapter() = default;
   std::string name() override { return "TanhGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "TanhGrad", false, true);
     return Pyboost_TanhGrad_Base(prim::kPrimTanhGrad, args);
   }
};


py::object Pyboost_Tanh_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Tanh start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gTanh.signatures_;
    static Converter converter(&ops::gTanh);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Tanh start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Tanh, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

          // Run op
          (void)op->Call(cast_input_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Tanh end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Tanh end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Tanh(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Tanh_Base(prim, args[1]);
}

class TanhPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   TanhPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~TanhPrimAdapter() = default;
   std::string name() override { return "Tanh"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Tanh", false, true);
     return Pyboost_Tanh_Base(prim::kPrimTanh, args);
   }
};


py::object Pyboost_Tile_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Tile start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gTile.signatures_;
    static Converter converter(&ops::gTile);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dims = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dims](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Tile start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Tile, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dims] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dims);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dims);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_dims});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_dims});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Tile end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Tile end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Tile(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Tile_Base(prim, args[1]);
}

class TilePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   TilePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~TilePrimAdapter() = default;
   std::string name() override { return "Tile"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Tile", false, true);
     return Pyboost_Tile_Base(prim::kPrimTile, args);
   }
};


py::object Pyboost_TopkExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_TopkExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gTopkExt.signatures_;
    static Converter converter(&ops::gTopkExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto k = converter.ToInt(args, kIndex1);
    auto dim = converter.ToInt(args, kIndex2);
    auto largest = converter.ToBool(args, kIndex3);
    auto sorted = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, k, dim, largest, sorted](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_TopkExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(TopkExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_k, cast_dim, cast_largest, cast_sorted] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, k, dim, largest, sorted);

          // Run op
          (void)op->Call(cast_input_tensor, cast_k, cast_dim, cast_largest, cast_sorted);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_k, cast_dim, cast_largest, cast_sorted});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_k, cast_dim, cast_largest, cast_sorted});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_TopkExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_TopkExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_TopkExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_TopkExt_Base(prim, args[1]);
}

class TopkExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   TopkExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~TopkExtPrimAdapter() = default;
   std::string name() override { return "TopkExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "TopkExt", false, true);
     return Pyboost_TopkExt_Base(prim::kPrimTopkExt, args);
   }
};


py::object Pyboost_Transpose_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Transpose start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gTranspose.signatures_;
    static Converter converter(&ops::gTranspose);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto input_perm = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, input_perm](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Transpose start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Transpose, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_input_perm] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, input_perm);

          // Run op
          (void)op->Call(cast_input_tensor, cast_input_perm);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_input_perm});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_input_perm});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Transpose end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Transpose end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Transpose(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Transpose_Base(prim, args[1]);
}

class TransposePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   TransposePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~TransposePrimAdapter() = default;
   std::string name() override { return "Transpose"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Transpose", false, true);
     return Pyboost_Transpose_Base(prim::kPrimTranspose, args);
   }
};


py::object Pyboost_Triu_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Triu start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gTriu.signatures_;
    static Converter converter(&ops::gTriu);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto diagonal = converter.ToInt(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, diagonal](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Triu start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Triu, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_diagonal] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, diagonal);

          // Run op
          (void)op->Call(cast_input_tensor, cast_diagonal);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_diagonal});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_diagonal});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Triu end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Triu end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Triu(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Triu_Base(prim, args[1]);
}

class TriuPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   TriuPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~TriuPrimAdapter() = default;
   std::string name() override { return "Triu"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Triu", false, true);
     return Pyboost_Triu_Base(prim::kPrimTriu, args);
   }
};


py::object Pyboost_UniformExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UniformExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUniformExt.signatures_;
    static Converter converter(&ops::gUniformExt);
    converter.Parse(args);
    auto tensor = converter.ToTensor(args, kIndex0);
    auto a = converter.ToScalar(args, kIndex1);
    auto b = converter.ToScalar(args, kIndex2);
    auto seed = converter.ToTensor(args, kIndex3);
    auto offset = converter.ToTensor(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [tensor, a, b, seed, offset](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UniformExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto tensor_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(tensor, true, op_run_info->requires_grad);
          auto seed_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(seed, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UniformExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_tensor_tensor, cast_a, cast_b, cast_seed_tensor, cast_offset_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensor_tensor, a, b, seed_tensor, offset_tensor);

          // Run op
          (void)op->Call(cast_tensor_tensor, cast_a, cast_b, cast_seed_tensor, cast_offset_tensor);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensor_tensor, cast_a, cast_b, cast_seed_tensor, cast_offset_tensor});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensor_tensor, cast_a, cast_b, cast_seed_tensor, cast_offset_tensor});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UniformExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UniformExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UniformExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UniformExt_Base(prim, args[1]);
}

class UniformExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UniformExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UniformExtPrimAdapter() = default;
   std::string name() override { return "UniformExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UniformExt", false, true);
     return Pyboost_UniformExt_Base(prim::kPrimUniformExt, args);
   }
};


py::object Pyboost_Unique2_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Unique2 start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUnique2.signatures_;
    static Converter converter(&ops::gUnique2);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto sorted = converter.ToBool(args, kIndex1);
    auto return_inverse = converter.ToBool(args, kIndex2);
    auto return_counts = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, sorted, return_inverse, return_counts](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Unique2 start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(Unique2, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_sorted, cast_return_inverse, cast_return_counts] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, sorted, return_inverse, return_counts);

          // Run op
          (void)op->Call(cast_input_tensor, cast_sorted, cast_return_inverse, cast_return_counts);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_sorted, cast_return_inverse, cast_return_counts});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_sorted, cast_return_inverse, cast_return_counts});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Unique2 end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Unique2 end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Unique2(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Unique2_Base(prim, args[1]);
}

class Unique2PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   Unique2PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~Unique2PrimAdapter() = default;
   std::string name() override { return "Unique2"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Unique2", false, true);
     return Pyboost_Unique2_Base(prim::kPrimUnique2, args);
   }
};


py::object Pyboost_UniqueDim_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UniqueDim start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUniqueDim.signatures_;
    static Converter converter(&ops::gUniqueDim);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto sorted = converter.ToBool(args, kIndex1);
    auto return_inverse = converter.ToBool(args, kIndex2);
    auto dim = converter.ToInt(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, sorted, return_inverse, dim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UniqueDim start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UniqueDim, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_sorted, cast_return_inverse, cast_dim] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, sorted, return_inverse, dim);

          // Run op
          (void)op->Call(cast_input_tensor, cast_sorted, cast_return_inverse, cast_dim);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_sorted, cast_return_inverse, cast_dim});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_sorted, cast_return_inverse, cast_dim});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UniqueDim end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UniqueDim end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UniqueDim(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UniqueDim_Base(prim, args[1]);
}

class UniqueDimPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UniqueDimPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UniqueDimPrimAdapter() = default;
   std::string name() override { return "UniqueDim"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UniqueDim", false, true);
     return Pyboost_UniqueDim_Base(prim::kPrimUniqueDim, args);
   }
};


py::object Pyboost_UnstackExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UnstackExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUnstackExt.signatures_;
    static Converter converter(&ops::gUnstackExt);
    converter.Parse(args);
    auto input_x = converter.ToTensor(args, kIndex0);
    auto axis = converter.ToInt(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input_x, axis](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UnstackExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input_x, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UnstackExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_x_tensor, cast_axis] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_x_tensor, axis);

          // Run op
          (void)op->Call(cast_input_x_tensor, cast_axis);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_x_tensor, cast_axis});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_x_tensor, cast_axis});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UnstackExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UnstackExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UnstackExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UnstackExt_Base(prim, args[1]);
}

class UnstackExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UnstackExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UnstackExtPrimAdapter() = default;
   std::string name() override { return "UnstackExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UnstackExt", false, true);
     return Pyboost_UnstackExt_Base(prim::kPrimUnstackExt, args);
   }
};


py::object Pyboost_UpsampleBilinear2DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleBilinear2DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleBilinear2DGrad.signatures_;
    static Converter converter(&ops::gUpsampleBilinear2DGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex3);
    auto align_corners = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input_size, output_size, scales, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleBilinear2DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleBilinear2DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_size, cast_output_size, cast_scales, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_size, output_size, scales, align_corners);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_size, cast_output_size, cast_scales, cast_align_corners);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_size, output_size_value, scales_value, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_size, output_size_value, scales_value, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleBilinear2DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleBilinear2DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleBilinear2DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleBilinear2DGrad_Base(prim, args[1]);
}

class UpsampleBilinear2DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleBilinear2DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleBilinear2DGradPrimAdapter() = default;
   std::string name() override { return "UpsampleBilinear2DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleBilinear2DGrad", false, true);
     return Pyboost_UpsampleBilinear2DGrad_Base(prim::kPrimUpsampleBilinear2DGrad, args);
   }
};


py::object Pyboost_UpsampleBilinear2D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleBilinear2D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleBilinear2D.signatures_;
    static Converter converter(&ops::gUpsampleBilinear2D);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex2);
    auto align_corners = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, output_size, scales, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleBilinear2D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleBilinear2D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_output_size, cast_scales, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, output_size, scales, align_corners);

          // Run op
          (void)op->Call(cast_x_tensor, cast_output_size, cast_scales, cast_align_corners);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, output_size_value, scales_value, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, output_size_value, scales_value, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleBilinear2D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleBilinear2D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleBilinear2D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleBilinear2D_Base(prim, args[1]);
}

class UpsampleBilinear2DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleBilinear2DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleBilinear2DPrimAdapter() = default;
   std::string name() override { return "UpsampleBilinear2D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleBilinear2D", false, true);
     return Pyboost_UpsampleBilinear2D_Base(prim::kPrimUpsampleBilinear2D, args);
   }
};


py::object Pyboost_UpsampleLinear1DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleLinear1DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleLinear1DGrad.signatures_;
    static Converter converter(&ops::gUpsampleLinear1DGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex3);
    auto align_corners = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input_size, output_size, scales, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleLinear1DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleLinear1DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_size, cast_output_size, cast_scales, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_size, output_size, scales, align_corners);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_size, cast_output_size, cast_scales, cast_align_corners);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_size, output_size_value, scales_value, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_size, output_size_value, scales_value, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleLinear1DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleLinear1DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleLinear1DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleLinear1DGrad_Base(prim, args[1]);
}

class UpsampleLinear1DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleLinear1DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleLinear1DGradPrimAdapter() = default;
   std::string name() override { return "UpsampleLinear1DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleLinear1DGrad", false, true);
     return Pyboost_UpsampleLinear1DGrad_Base(prim::kPrimUpsampleLinear1DGrad, args);
   }
};


py::object Pyboost_UpsampleLinear1D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleLinear1D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleLinear1D.signatures_;
    static Converter converter(&ops::gUpsampleLinear1D);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex2);
    auto align_corners = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, output_size, scales, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleLinear1D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleLinear1D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_output_size, cast_scales, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, output_size, scales, align_corners);

          // Run op
          (void)op->Call(cast_x_tensor, cast_output_size, cast_scales, cast_align_corners);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, output_size_value, scales_value, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, output_size_value, scales_value, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleLinear1D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleLinear1D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleLinear1D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleLinear1D_Base(prim, args[1]);
}

class UpsampleLinear1DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleLinear1DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleLinear1DPrimAdapter() = default;
   std::string name() override { return "UpsampleLinear1D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleLinear1D", false, true);
     return Pyboost_UpsampleLinear1D_Base(prim::kPrimUpsampleLinear1D, args);
   }
};


py::object Pyboost_UpsampleNearest1DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest1DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleNearest1DGrad.signatures_;
    static Converter converter(&ops::gUpsampleNearest1DGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input_size, output_size, scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest1DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleNearest1DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_size, cast_output_size, cast_scales] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_size, output_size, scales);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_size, cast_output_size, cast_scales);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_size, output_size_value, scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_size, output_size_value, scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest1DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest1DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleNearest1DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleNearest1DGrad_Base(prim, args[1]);
}

class UpsampleNearest1DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleNearest1DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleNearest1DGradPrimAdapter() = default;
   std::string name() override { return "UpsampleNearest1DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleNearest1DGrad", false, true);
     return Pyboost_UpsampleNearest1DGrad_Base(prim::kPrimUpsampleNearest1DGrad, args);
   }
};


py::object Pyboost_UpsampleNearest1D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest1D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleNearest1D.signatures_;
    static Converter converter(&ops::gUpsampleNearest1D);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, output_size, scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest1D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleNearest1D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_output_size, cast_scales] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, output_size, scales);

          // Run op
          (void)op->Call(cast_x_tensor, cast_output_size, cast_scales);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, output_size_value, scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, output_size_value, scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest1D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest1D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleNearest1D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleNearest1D_Base(prim, args[1]);
}

class UpsampleNearest1DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleNearest1DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleNearest1DPrimAdapter() = default;
   std::string name() override { return "UpsampleNearest1D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleNearest1D", false, true);
     return Pyboost_UpsampleNearest1D_Base(prim::kPrimUpsampleNearest1D, args);
   }
};


py::object Pyboost_UpsampleNearest2DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest2DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleNearest2DGrad.signatures_;
    static Converter converter(&ops::gUpsampleNearest2DGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input_size, output_size, scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest2DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleNearest2DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_size, cast_output_size, cast_scales] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_size, output_size, scales);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_size, cast_output_size, cast_scales);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_size, output_size_value, scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_size, output_size_value, scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest2DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest2DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleNearest2DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleNearest2DGrad_Base(prim, args[1]);
}

class UpsampleNearest2DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleNearest2DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleNearest2DGradPrimAdapter() = default;
   std::string name() override { return "UpsampleNearest2DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleNearest2DGrad", false, true);
     return Pyboost_UpsampleNearest2DGrad_Base(prim::kPrimUpsampleNearest2DGrad, args);
   }
};


py::object Pyboost_UpsampleNearest2D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest2D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleNearest2D.signatures_;
    static Converter converter(&ops::gUpsampleNearest2D);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, output_size, scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest2D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleNearest2D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_output_size, cast_scales] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, output_size, scales);

          // Run op
          (void)op->Call(cast_x_tensor, cast_output_size, cast_scales);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, output_size_value, scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, output_size_value, scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest2D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest2D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleNearest2D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleNearest2D_Base(prim, args[1]);
}

class UpsampleNearest2DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleNearest2DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleNearest2DPrimAdapter() = default;
   std::string name() override { return "UpsampleNearest2D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleNearest2D", false, true);
     return Pyboost_UpsampleNearest2D_Base(prim::kPrimUpsampleNearest2D, args);
   }
};


py::object Pyboost_UpsampleNearest3DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest3DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleNearest3DGrad.signatures_;
    static Converter converter(&ops::gUpsampleNearest3DGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input_size, output_size, scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest3DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleNearest3DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_size, cast_output_size, cast_scales] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_size, output_size, scales);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_size, cast_output_size, cast_scales);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_size, output_size_value, scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_size, output_size_value, scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest3DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest3DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleNearest3DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleNearest3DGrad_Base(prim, args[1]);
}

class UpsampleNearest3DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleNearest3DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleNearest3DGradPrimAdapter() = default;
   std::string name() override { return "UpsampleNearest3DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleNearest3DGrad", false, true);
     return Pyboost_UpsampleNearest3DGrad_Base(prim::kPrimUpsampleNearest3DGrad, args);
   }
};


py::object Pyboost_UpsampleNearest3D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest3D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleNearest3D.signatures_;
    static Converter converter(&ops::gUpsampleNearest3D);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex2);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, output_size, scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest3D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleNearest3D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_output_size, cast_scales] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, output_size, scales);

          // Run op
          (void)op->Call(cast_x_tensor, cast_output_size, cast_scales);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, output_size_value, scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, output_size_value, scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleNearest3D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleNearest3D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleNearest3D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleNearest3D_Base(prim, args[1]);
}

class UpsampleNearest3DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleNearest3DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleNearest3DPrimAdapter() = default;
   std::string name() override { return "UpsampleNearest3D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleNearest3D", false, true);
     return Pyboost_UpsampleNearest3D_Base(prim::kPrimUpsampleNearest3D, args);
   }
};


py::object Pyboost_UpsampleTrilinear3DGrad_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleTrilinear3DGrad start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleTrilinear3DGrad.signatures_;
    static Converter converter(&ops::gUpsampleTrilinear3DGrad);
    converter.Parse(args);
    auto dy = converter.ToTensor(args, kIndex0);
    auto input_size = converter.ToIntList<py::tuple>(args, kIndex1);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex2);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex3);
    auto align_corners = converter.ToBool(args, kIndex4);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [dy, input_size, output_size, scales, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleTrilinear3DGrad start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto dy_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(dy, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleTrilinear3DGrad, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_dy_tensor, cast_input_size, cast_output_size, cast_scales, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, dy_tensor, input_size, output_size, scales, align_corners);

          // Run op
          (void)op->Call(cast_dy_tensor, cast_input_size, cast_output_size, cast_scales, cast_align_corners);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_dy_tensor, cast_input_size, output_size_value, scales_value, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_dy_tensor, cast_input_size, output_size_value, scales_value, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleTrilinear3DGrad end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleTrilinear3DGrad end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleTrilinear3DGrad(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleTrilinear3DGrad_Base(prim, args[1]);
}

class UpsampleTrilinear3DGradPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleTrilinear3DGradPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleTrilinear3DGradPrimAdapter() = default;
   std::string name() override { return "UpsampleTrilinear3DGrad"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleTrilinear3DGrad", false, true);
     return Pyboost_UpsampleTrilinear3DGrad_Base(prim::kPrimUpsampleTrilinear3DGrad, args);
   }
};


py::object Pyboost_UpsampleTrilinear3D_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleTrilinear3D start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gUpsampleTrilinear3D.signatures_;
    static Converter converter(&ops::gUpsampleTrilinear3D);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto output_size = converter.ToIntListOptional<py::tuple>(args, kIndex1);
    auto scales = converter.ToFloatListOptional<py::tuple>(args, kIndex2);
    auto align_corners = converter.ToBool(args, kIndex3);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, output_size, scales, align_corners](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleTrilinear3D start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(UpsampleTrilinear3D, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_output_size, cast_scales, cast_align_corners] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, output_size, scales, align_corners);

          // Run op
          (void)op->Call(cast_x_tensor, cast_output_size, cast_scales, cast_align_corners);
          auto output_size_value = PyNativeAlgo::PyBoost::OptionalToValue(output_size);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(scales);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, output_size_value, scales_value, cast_align_corners});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, output_size_value, scales_value, cast_align_corners});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_UpsampleTrilinear3D end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_UpsampleTrilinear3D end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_UpsampleTrilinear3D(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_UpsampleTrilinear3D_Base(prim, args[1]);
}

class UpsampleTrilinear3DPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   UpsampleTrilinear3DPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~UpsampleTrilinear3DPrimAdapter() = default;
   std::string name() override { return "UpsampleTrilinear3D"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "UpsampleTrilinear3D", false, true);
     return Pyboost_UpsampleTrilinear3D_Base(prim::kPrimUpsampleTrilinear3D, args);
   }
};


py::object Pyboost_View_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_View start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gView.signatures_;
    static Converter converter(&ops::gView);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto shape = converter.ToIntList<py::tuple>(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, shape](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_View start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(View, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_shape] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, shape);

          // Run op
          (void)op->Call(cast_input_tensor, cast_shape);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_shape});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_shape});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_View end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_View end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_View(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_View_Base(prim, args[1]);
}

class ViewPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ViewPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ViewPrimAdapter() = default;
   std::string name() override { return "View"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "View", false, true);
     return Pyboost_View_Base(prim::kPrimView, args);
   }
};


py::object Pyboost_ZerosLikeExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_ZerosLikeExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gZerosLikeExt.signatures_;
    static Converter converter(&ops::gZerosLikeExt);
    converter.Parse(args);
    auto input = converter.ToTensor(args, kIndex0);
    auto dtype = converter.ToDtypeOptional(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [input, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_ZerosLikeExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(ZerosLikeExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_input_tensor, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, dtype);

          // Run op
          (void)op->Call(cast_input_tensor, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_ZerosLikeExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_ZerosLikeExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_ZerosLikeExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_ZerosLikeExt_Base(prim, args[1]);
}

class ZerosLikeExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ZerosLikeExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ZerosLikeExtPrimAdapter() = default;
   std::string name() override { return "ZerosLikeExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "ZerosLikeExt", false, true);
     return Pyboost_ZerosLikeExt_Base(prim::kPrimZerosLikeExt, args);
   }
};


py::object Pyboost_Zeros_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_Zeros start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gZeros.signatures_;
    static Converter converter(&ops::gZeros);
    converter.Parse(args);
    auto size = converter.ToIntList<py::tuple>(args, kIndex0);
    auto dtype = converter.ToDtypeOptional(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [size, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_Zeros start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.


          // Create op
          auto op = CREATE_PYBOOST_OP(Zeros, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_size, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, size, dtype);

          // Run op
          (void)op->Call(cast_size, cast_dtype);
          auto dtype_value = PyNativeAlgo::PyBoost::OptionalToValue(dtype);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_size, dtype_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_size, dtype_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_Zeros end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Zeros end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_Zeros(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_Zeros_Base(prim, args[1]);
}

class ZerosPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ZerosPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~ZerosPrimAdapter() = default;
   std::string name() override { return "Zeros"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "Zeros", false, true);
     return Pyboost_Zeros_Base(prim::kPrimZeros, args);
   }
};


py::object Pyboost_DynamicQuantExt_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_DynamicQuantExt start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gDynamicQuantExt.signatures_;
    static Converter converter(&ops::gDynamicQuantExt);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto smooth_scales = converter.ToTensorOptional(args, kIndex1);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, smooth_scales](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_DynamicQuantExt start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto smooth_scales_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(smooth_scales, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(DynamicQuantExt, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_smooth_scales_optional] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, smooth_scales_optional);

          // Run op
          (void)op->Call(cast_x_tensor, cast_smooth_scales_optional);
          auto smooth_scales_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_smooth_scales_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, smooth_scales_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, smooth_scales_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_DynamicQuantExt end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_DynamicQuantExt end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_DynamicQuantExt(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_DynamicQuantExt_Base(prim, args[1]);
}

class DynamicQuantExtPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   DynamicQuantExtPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~DynamicQuantExtPrimAdapter() = default;
   std::string name() override { return "DynamicQuantExt"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "DynamicQuantExt", false, true);
     return Pyboost_DynamicQuantExt_Base(prim::kPrimDynamicQuantExt, args);
   }
};


py::object Pyboost_FusedInferAttentionScore_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_FusedInferAttentionScore start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gFusedInferAttentionScore.signatures_;
    static Converter converter(&ops::gFusedInferAttentionScore);
    converter.Parse(args);
    auto query = converter.ToTensor(args, kIndex0);
    auto key = converter.ToTensorList<py::tuple>(args, kIndex1);
    auto value = converter.ToTensorList<py::tuple>(args, kIndex2);
    auto pse_shift = converter.ToTensorOptional(args, kIndex3);
    auto attn_mask = converter.ToTensorOptional(args, kIndex4);
    auto actual_seq_lengths = converter.ToTensorOptional(args, kIndex5);
    auto actual_seq_lengths_kv = converter.ToTensorOptional(args, kIndex6);
    auto dequant_scale1 = converter.ToTensorOptional(args, kIndex7);
    auto quant_scale1 = converter.ToTensorOptional(args, kIndex8);
    auto dequant_scale2 = converter.ToTensorOptional(args, kIndex9);
    auto quant_scale2 = converter.ToTensorOptional(args, kIndex10);
    auto quant_offset2 = converter.ToTensorOptional(args, kIndex11);
    auto antiquant_scale = converter.ToTensorOptional(args, kIndex12);
    auto antiquant_offset = converter.ToTensorOptional(args, kIndex13);
    auto block_table = converter.ToTensorOptional(args, kIndex14);
    auto query_padding_size = converter.ToTensorOptional(args, kIndex15);
    auto kv_padding_size = converter.ToTensorOptional(args, kIndex16);
    auto num_heads = converter.ToInt(args, kIndex17);
    auto scale_value = converter.ToFloat(args, kIndex18);
    auto pre_tokens = converter.ToInt(args, kIndex19);
    auto next_tokens = converter.ToInt(args, kIndex20);
    auto input_layout = converter.ToInt(args, kIndex21);
    auto num_key_value_heads = converter.ToInt(args, kIndex22);
    auto sparse_mode = converter.ToInt(args, kIndex23);
    auto inner_precise = converter.ToInt(args, kIndex24);
    auto block_size = converter.ToInt(args, kIndex25);
    auto antiquant_mode = converter.ToInt(args, kIndex26);
    auto softmax_lse_flag = converter.ToBool(args, kIndex27);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [query, key, value, pse_shift, attn_mask, actual_seq_lengths, actual_seq_lengths_kv, dequant_scale1, quant_scale1, dequant_scale2, quant_scale2, quant_offset2, antiquant_scale, antiquant_offset, block_table, query_padding_size, kv_padding_size, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_FusedInferAttentionScore start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto query_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(query, true, op_run_info->requires_grad);
          auto key_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(key, true, op_run_info->requires_grad);
          auto value_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(value, true, op_run_info->requires_grad);
          auto pse_shift_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(pse_shift, true, op_run_info->requires_grad);
          auto attn_mask_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(attn_mask, true, op_run_info->requires_grad);
          auto actual_seq_lengths_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(actual_seq_lengths, true, op_run_info->requires_grad);
          auto actual_seq_lengths_kv_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(actual_seq_lengths_kv, true, op_run_info->requires_grad);
          auto dequant_scale1_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(dequant_scale1, true, op_run_info->requires_grad);
          auto quant_scale1_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(quant_scale1, true, op_run_info->requires_grad);
          auto dequant_scale2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(dequant_scale2, true, op_run_info->requires_grad);
          auto quant_scale2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(quant_scale2, true, op_run_info->requires_grad);
          auto quant_offset2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(quant_offset2, true, op_run_info->requires_grad);
          auto antiquant_scale_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_scale, true, op_run_info->requires_grad);
          auto antiquant_offset_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_offset, true, op_run_info->requires_grad);
          auto block_table_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(block_table, true, op_run_info->requires_grad);
          auto query_padding_size_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(query_padding_size, true, op_run_info->requires_grad);
          auto kv_padding_size_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(kv_padding_size, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(FusedInferAttentionScore, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_query_tensor, cast_key_tensor_list, cast_value_tensor_list, cast_pse_shift_optional, cast_attn_mask_optional, cast_actual_seq_lengths_optional, cast_actual_seq_lengths_kv_optional, cast_dequant_scale1_optional, cast_quant_scale1_optional, cast_dequant_scale2_optional, cast_quant_scale2_optional, cast_quant_offset2_optional, cast_antiquant_scale_optional, cast_antiquant_offset_optional, cast_block_table_optional, cast_query_padding_size_optional, cast_kv_padding_size_optional, cast_num_heads, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_input_layout, cast_num_key_value_heads, cast_sparse_mode, cast_inner_precise, cast_block_size, cast_antiquant_mode, cast_softmax_lse_flag] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, query_tensor, key_tensor_list, value_tensor_list, pse_shift_optional, attn_mask_optional, actual_seq_lengths_optional, actual_seq_lengths_kv_optional, dequant_scale1_optional, quant_scale1_optional, dequant_scale2_optional, quant_scale2_optional, quant_offset2_optional, antiquant_scale_optional, antiquant_offset_optional, block_table_optional, query_padding_size_optional, kv_padding_size_optional, num_heads, scale_value, pre_tokens, next_tokens, input_layout, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag);

          // Run op
          (void)op->Call(cast_query_tensor, cast_key_tensor_list, cast_value_tensor_list, cast_pse_shift_optional, cast_attn_mask_optional, cast_actual_seq_lengths_optional, cast_actual_seq_lengths_kv_optional, cast_dequant_scale1_optional, cast_quant_scale1_optional, cast_dequant_scale2_optional, cast_quant_scale2_optional, cast_quant_offset2_optional, cast_antiquant_scale_optional, cast_antiquant_offset_optional, cast_block_table_optional, cast_query_padding_size_optional, cast_kv_padding_size_optional, cast_num_heads, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_input_layout, cast_num_key_value_heads, cast_sparse_mode, cast_inner_precise, cast_block_size, cast_antiquant_mode, cast_softmax_lse_flag);
          auto pse_shift_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_pse_shift_optional);
          auto attn_mask_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_attn_mask_optional);
          auto actual_seq_lengths_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_actual_seq_lengths_optional);
          auto actual_seq_lengths_kv_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_actual_seq_lengths_kv_optional);
          auto dequant_scale1_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_dequant_scale1_optional);
          auto quant_scale1_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_quant_scale1_optional);
          auto dequant_scale2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_dequant_scale2_optional);
          auto quant_scale2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_quant_scale2_optional);
          auto quant_offset2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_quant_offset2_optional);
          auto antiquant_scale_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_scale_optional);
          auto antiquant_offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_offset_optional);
          auto block_table_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_block_table_optional);
          auto query_padding_size_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_query_padding_size_optional);
          auto kv_padding_size_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_kv_padding_size_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_query_tensor, cast_key_tensor_list, cast_value_tensor_list, pse_shift_value, attn_mask_value, actual_seq_lengths_value, actual_seq_lengths_kv_value, dequant_scale1_value, quant_scale1_value, dequant_scale2_value, quant_scale2_value, quant_offset2_value, antiquant_scale_value, antiquant_offset_value, block_table_value, query_padding_size_value, kv_padding_size_value, cast_num_heads, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_input_layout, cast_num_key_value_heads, cast_sparse_mode, cast_inner_precise, cast_block_size, cast_antiquant_mode, cast_softmax_lse_flag});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_query_tensor, cast_key_tensor_list, cast_value_tensor_list, pse_shift_value, attn_mask_value, actual_seq_lengths_value, actual_seq_lengths_kv_value, dequant_scale1_value, quant_scale1_value, dequant_scale2_value, quant_scale2_value, quant_offset2_value, antiquant_scale_value, antiquant_offset_value, block_table_value, query_padding_size_value, kv_padding_size_value, cast_num_heads, cast_scale_value, cast_pre_tokens, cast_next_tokens, cast_input_layout, cast_num_key_value_heads, cast_sparse_mode, cast_inner_precise, cast_block_size, cast_antiquant_mode, cast_softmax_lse_flag});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_FusedInferAttentionScore end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_FusedInferAttentionScore end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_FusedInferAttentionScore(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_FusedInferAttentionScore_Base(prim, args[1]);
}

class FusedInferAttentionScorePrimAdapter: public PrimitiveFunctionAdapter {
  public:
   FusedInferAttentionScorePrimAdapter() : PrimitiveFunctionAdapter() {}
   ~FusedInferAttentionScorePrimAdapter() = default;
   std::string name() override { return "FusedInferAttentionScore"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "FusedInferAttentionScore", false, true);
     return Pyboost_FusedInferAttentionScore_Base(prim::kPrimFusedInferAttentionScore, args);
   }
};


py::object Pyboost_GroupedMatmul_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_GroupedMatmul start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gGroupedMatmul.signatures_;
    static Converter converter(&ops::gGroupedMatmul);
    converter.Parse(args);
    auto x = converter.ToTensorList<py::tuple>(args, kIndex0);
    auto weight = converter.ToTensorList<py::tuple>(args, kIndex1);
    auto bias = converter.ToTensorListOptional<py::tuple>(args, kIndex2);
    auto scale = converter.ToTensorListOptional<py::tuple>(args, kIndex3);
    auto offset = converter.ToTensorListOptional<py::tuple>(args, kIndex4);
    auto antiquant_scale = converter.ToTensorListOptional<py::tuple>(args, kIndex5);
    auto antiquant_offset = converter.ToTensorListOptional<py::tuple>(args, kIndex6);
    auto group_list = converter.ToTensorOptional(args, kIndex7);
    auto split_item = converter.ToInt(args, kIndex8);
    auto group_type = converter.ToInt(args, kIndex9);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, weight, bias, scale, offset, antiquant_scale, antiquant_offset, group_list, split_item, group_type](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_GroupedMatmul start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(x, true, op_run_info->requires_grad);
          auto weight_tensor_list = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(weight, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(bias, true, op_run_info->requires_grad);
          auto scale_optional = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(scale, true, op_run_info->requires_grad);
          auto offset_optional = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(offset, true, op_run_info->requires_grad);
          auto antiquant_scale_optional = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(antiquant_scale, true, op_run_info->requires_grad);
          auto antiquant_offset_optional = PyNativeAlgo::Common::ConvertStubNodeToValueTuple(antiquant_offset, true, op_run_info->requires_grad);
          auto group_list_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(group_list, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(GroupedMatmul, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor_list, cast_weight_tensor_list, cast_bias_optional, cast_scale_optional, cast_offset_optional, cast_antiquant_scale_optional, cast_antiquant_offset_optional, cast_group_list_optional, cast_split_item, cast_group_type] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor_list, weight_tensor_list, bias_optional, scale_optional, offset_optional, antiquant_scale_optional, antiquant_offset_optional, group_list_optional, split_item, group_type);

          // Run op
          (void)op->Call(cast_x_tensor_list, cast_weight_tensor_list, cast_bias_optional, cast_scale_optional, cast_offset_optional, cast_antiquant_scale_optional, cast_antiquant_offset_optional, cast_group_list_optional, cast_split_item, cast_group_type);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);
          auto scale_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_scale_optional);
          auto offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_offset_optional);
          auto antiquant_scale_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_scale_optional);
          auto antiquant_offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_offset_optional);
          auto group_list_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_group_list_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor_list, cast_weight_tensor_list, bias_value, scale_value, offset_value, antiquant_scale_value, antiquant_offset_value, group_list_value, cast_split_item, cast_group_type});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor_list, cast_weight_tensor_list, bias_value, scale_value, offset_value, antiquant_scale_value, antiquant_offset_value, group_list_value, cast_split_item, cast_group_type});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_GroupedMatmul end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_GroupedMatmul end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_GroupedMatmul(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_GroupedMatmul_Base(prim, args[1]);
}

class GroupedMatmulPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   GroupedMatmulPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~GroupedMatmulPrimAdapter() = default;
   std::string name() override { return "GroupedMatmul"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "GroupedMatmul", false, true);
     return Pyboost_GroupedMatmul_Base(prim::kPrimGroupedMatmul, args);
   }
};


py::object Pyboost_MoeFinalizeRouting_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_MoeFinalizeRouting start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gMoeFinalizeRouting.signatures_;
    static Converter converter(&ops::gMoeFinalizeRouting);
    converter.Parse(args);
    auto expanded_x = converter.ToTensor(args, kIndex0);
    auto x1 = converter.ToTensor(args, kIndex1);
    auto x2 = converter.ToTensorOptional(args, kIndex2);
    auto bias = converter.ToTensorOptional(args, kIndex3);
    auto scales = converter.ToTensorOptional(args, kIndex4);
    auto expanded_row_idx = converter.ToTensorOptional(args, kIndex5);
    auto expanded_expert_idx = converter.ToTensorOptional(args, kIndex6);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [expanded_x, x1, x2, bias, scales, expanded_row_idx, expanded_expert_idx](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_MoeFinalizeRouting start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto expanded_x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(expanded_x, true, op_run_info->requires_grad);
          auto x1_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x1, true, op_run_info->requires_grad);
          auto x2_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(x2, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);
          auto scales_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(scales, true, op_run_info->requires_grad);
          auto expanded_row_idx_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(expanded_row_idx, true, op_run_info->requires_grad);
          auto expanded_expert_idx_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(expanded_expert_idx, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(MoeFinalizeRouting, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_expanded_x_tensor, cast_x1_tensor, cast_x2_optional, cast_bias_optional, cast_scales_optional, cast_expanded_row_idx_optional, cast_expanded_expert_idx_optional] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, expanded_x_tensor, x1_tensor, x2_optional, bias_optional, scales_optional, expanded_row_idx_optional, expanded_expert_idx_optional);

          // Run op
          (void)op->Call(cast_expanded_x_tensor, cast_x1_tensor, cast_x2_optional, cast_bias_optional, cast_scales_optional, cast_expanded_row_idx_optional, cast_expanded_expert_idx_optional);
          auto x2_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_x2_optional);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);
          auto scales_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_scales_optional);
          auto expanded_row_idx_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_expanded_row_idx_optional);
          auto expanded_expert_idx_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_expanded_expert_idx_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_expanded_x_tensor, cast_x1_tensor, x2_value, bias_value, scales_value, expanded_row_idx_value, expanded_expert_idx_value});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_expanded_x_tensor, cast_x1_tensor, x2_value, bias_value, scales_value, expanded_row_idx_value, expanded_expert_idx_value});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_MoeFinalizeRouting end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_MoeFinalizeRouting end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_MoeFinalizeRouting(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_MoeFinalizeRouting_Base(prim, args[1]);
}

class MoeFinalizeRoutingPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   MoeFinalizeRoutingPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~MoeFinalizeRoutingPrimAdapter() = default;
   std::string name() override { return "MoeFinalizeRouting"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "MoeFinalizeRouting", false, true);
     return Pyboost_MoeFinalizeRouting_Base(prim::kPrimMoeFinalizeRouting, args);
   }
};


py::object Pyboost_QuantBatchMatmul_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_QuantBatchMatmul start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gQuantBatchMatmul.signatures_;
    static Converter converter(&ops::gQuantBatchMatmul);
    converter.Parse(args);
    auto x1 = converter.ToTensor(args, kIndex0);
    auto x2 = converter.ToTensor(args, kIndex1);
    auto scale = converter.ToTensor(args, kIndex2);
    auto offset = converter.ToTensorOptional(args, kIndex3);
    auto bias = converter.ToTensorOptional(args, kIndex4);
    auto transpose_x1 = converter.ToBool(args, kIndex5);
    auto transpose_x2 = converter.ToBool(args, kIndex6);
    auto dtype = converter.ToDtype(args, kIndex7);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x1, x2, scale, offset, bias, transpose_x1, transpose_x2, dtype](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_QuantBatchMatmul start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x1_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x1, true, op_run_info->requires_grad);
          auto x2_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x2, true, op_run_info->requires_grad);
          auto scale_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(scale, true, op_run_info->requires_grad);
          auto offset_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(QuantBatchMatmul, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
          auto [cast_x1_tensor, cast_x2_tensor, cast_scale_tensor, cast_offset_optional, cast_bias_optional, cast_transpose_x1, cast_transpose_x2, cast_dtype] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, x1_tensor, x2_tensor, scale_tensor, offset_optional, bias_optional, transpose_x1, transpose_x2, dtype);

          // Run op
          (void)op->Call(cast_x1_tensor, cast_x2_tensor, cast_scale_tensor, cast_offset_optional, cast_bias_optional, cast_transpose_x1, cast_transpose_x2, cast_dtype);
          auto offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_offset_optional);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x1_tensor, cast_x2_tensor, cast_scale_tensor, offset_value, bias_value, cast_transpose_x1, cast_transpose_x2, cast_dtype});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x1_tensor, cast_x2_tensor, cast_scale_tensor, offset_value, bias_value, cast_transpose_x1, cast_transpose_x2, cast_dtype});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_QuantBatchMatmul end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_QuantBatchMatmul end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_QuantBatchMatmul(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_QuantBatchMatmul_Base(prim, args[1]);
}

class QuantBatchMatmulPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   QuantBatchMatmulPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~QuantBatchMatmulPrimAdapter() = default;
   std::string name() override { return "QuantBatchMatmul"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "QuantBatchMatmul", false, true);
     return Pyboost_QuantBatchMatmul_Base(prim::kPrimQuantBatchMatmul, args);
   }
};


py::object Pyboost_QuantV2_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_QuantV2 start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gQuantV2.signatures_;
    static Converter converter(&ops::gQuantV2);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto scale = converter.ToTensor(args, kIndex1);
    auto offset = converter.ToTensor(args, kIndex2);
    auto sqrt_mode = converter.ToBool(args, kIndex3);
    auto rounding_mode = converter.ToInt(args, kIndex4);
    auto dst_type = converter.ToDtype(args, kIndex5);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, scale, offset, sqrt_mode, rounding_mode, dst_type](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_QuantV2 start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto scale_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(scale, true, op_run_info->requires_grad);
          auto offset_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(offset, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(QuantV2, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_scale_tensor, cast_offset_tensor, cast_sqrt_mode, cast_rounding_mode, cast_dst_type] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, scale_tensor, offset_tensor, sqrt_mode, rounding_mode, dst_type);

          // Run op
          (void)op->Call(cast_x_tensor, cast_scale_tensor, cast_offset_tensor, cast_sqrt_mode, cast_rounding_mode, cast_dst_type);


          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_scale_tensor, cast_offset_tensor, cast_sqrt_mode, cast_rounding_mode, cast_dst_type});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_scale_tensor, cast_offset_tensor, cast_sqrt_mode, cast_rounding_mode, cast_dst_type});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_QuantV2 end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_QuantV2 end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_QuantV2(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_QuantV2_Base(prim, args[1]);
}

class QuantV2PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   QuantV2PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~QuantV2PrimAdapter() = default;
   std::string name() override { return "QuantV2"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "QuantV2", false, true);
     return Pyboost_QuantV2_Base(prim::kPrimQuantV2, args);
   }
};


py::object Pyboost_WeightQuantBatchMatmul_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run Pyboost_WeightQuantBatchMatmul start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gWeightQuantBatchMatmul.signatures_;
    static Converter converter(&ops::gWeightQuantBatchMatmul);
    converter.Parse(args);
    auto x = converter.ToTensor(args, kIndex0);
    auto weight = converter.ToTensor(args, kIndex1);
    auto antiquant_scale = converter.ToTensor(args, kIndex2);
    auto antiquant_offset = converter.ToTensorOptional(args, kIndex3);
    auto quant_scale = converter.ToTensorOptional(args, kIndex4);
    auto quant_offset = converter.ToTensorOptional(args, kIndex5);
    auto bias = converter.ToTensorOptional(args, kIndex6);
    auto transpose_x = converter.ToBool(args, kIndex7);
    auto transpose_weight = converter.ToBool(args, kIndex8);
    auto antiquant_group_size = converter.ToInt(args, kIndex9);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
      std::make_shared<FrontendTask>(
        [x, weight, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x, transpose_weight, antiquant_group_size](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task Pyboost_WeightQuantBatchMatmul start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          auto x_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(x, true, op_run_info->requires_grad);
          auto weight_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(weight, true, op_run_info->requires_grad);
          auto antiquant_scale_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_scale, true, op_run_info->requires_grad);
          auto antiquant_offset_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(antiquant_offset, true, op_run_info->requires_grad);
          auto quant_scale_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(quant_scale, true, op_run_info->requires_grad);
          auto quant_offset_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(quant_offset, true, op_run_info->requires_grad);
          auto bias_optional = PyNativeAlgo::Common::ConvertStubNodeToTensor(bias, true, op_run_info->requires_grad);

          // Create op
          auto op = CREATE_PYBOOST_OP(WeightQuantBatchMatmul, op_run_info->base_op_run_info.device_target);

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{};
          auto [cast_x_tensor, cast_weight_tensor, cast_antiquant_scale_tensor, cast_antiquant_offset_optional, cast_quant_scale_optional, cast_quant_offset_optional, cast_bias_optional, cast_transpose_x, cast_transpose_weight, cast_antiquant_group_size] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, x_tensor, weight_tensor, antiquant_scale_tensor, antiquant_offset_optional, quant_scale_optional, quant_offset_optional, bias_optional, transpose_x, transpose_weight, antiquant_group_size);

          // Run op
          (void)op->Call(cast_x_tensor, cast_weight_tensor, cast_antiquant_scale_tensor, cast_antiquant_offset_optional, cast_quant_scale_optional, cast_quant_offset_optional, cast_bias_optional, cast_transpose_x, cast_transpose_weight, cast_antiquant_group_size);
          auto antiquant_offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_antiquant_offset_optional);
          auto quant_scale_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_quant_scale_optional);
          auto quant_offset_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_quant_offset_optional);
          auto bias_value = PyNativeAlgo::PyBoost::OptionalToValue(cast_bias_optional);

          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_x_tensor, cast_weight_tensor, cast_antiquant_scale_tensor, antiquant_offset_value, quant_scale_value, quant_offset_value, bias_value, cast_transpose_x, cast_transpose_weight, cast_antiquant_group_size});

          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_x_tensor, cast_weight_tensor, cast_antiquant_scale_tensor, antiquant_offset_value, quant_scale_value, quant_offset_value, bias_value, cast_transpose_x, cast_transpose_weight, cast_antiquant_group_size});
          }
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task Pyboost_WeightQuantBatchMatmul end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run Pyboost_WeightQuantBatchMatmul end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object Pyboost_WeightQuantBatchMatmul(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return Pyboost_WeightQuantBatchMatmul_Base(prim, args[1]);
}

class WeightQuantBatchMatmulPrimAdapter: public PrimitiveFunctionAdapter {
  public:
   WeightQuantBatchMatmulPrimAdapter() : PrimitiveFunctionAdapter() {}
   ~WeightQuantBatchMatmulPrimAdapter() = default;
   std::string name() override { return "WeightQuantBatchMatmul"; }
   py::object Call(const py::args &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "WeightQuantBatchMatmul", false, true);
     return Pyboost_WeightQuantBatchMatmul_Base(prim::kPrimWeightQuantBatchMatmul, args);
   }
};

void RegisterPyBoostFunction(py::module *m) {
    (void)py::class_<AbsPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AbsPrimAdapter>>(
      *m, "AbsPrim_")
      .def(py::init<>())
      .def("__call__", &AbsPrimAdapter::Call, "Call Abs op.");
    m->def("pyboost_abs", &mindspore::pynative::Pyboost_Abs, "Encrypt the data.");
    (void)py::class_<AdamWPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AdamWPrimAdapter>>(
      *m, "AdamWPrim_")
      .def(py::init<>())
      .def("__call__", &AdamWPrimAdapter::Call, "Call AdamW op.");
    m->def("pyboost_adamw", &mindspore::pynative::Pyboost_AdamW, "Encrypt the data.");
    (void)py::class_<AddExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AddExtPrimAdapter>>(
      *m, "AddExtPrim_")
      .def(py::init<>())
      .def("__call__", &AddExtPrimAdapter::Call, "Call AddExt op.");
    m->def("pyboost_add_ext", &mindspore::pynative::Pyboost_AddExt, "Encrypt the data.");
    (void)py::class_<AddLayerNormV2PrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AddLayerNormV2PrimAdapter>>(
      *m, "AddLayerNormV2Prim_")
      .def(py::init<>())
      .def("__call__", &AddLayerNormV2PrimAdapter::Call, "Call AddLayerNormV2 op.");
    m->def("pyboost_add_layernorm_v2", &mindspore::pynative::Pyboost_AddLayerNormV2, "Encrypt the data.");
    (void)py::class_<AddPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AddPrimAdapter>>(
      *m, "AddPrim_")
      .def(py::init<>())
      .def("__call__", &AddPrimAdapter::Call, "Call Add op.");
    m->def("pyboost_add", &mindspore::pynative::Pyboost_Add, "Encrypt the data.");
    (void)py::class_<AddmmPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AddmmPrimAdapter>>(
      *m, "AddmmPrim_")
      .def(py::init<>())
      .def("__call__", &AddmmPrimAdapter::Call, "Call Addmm op.");
    m->def("pyboost_addmm", &mindspore::pynative::Pyboost_Addmm, "Encrypt the data.");
    (void)py::class_<ArangePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ArangePrimAdapter>>(
      *m, "ArangePrim_")
      .def(py::init<>())
      .def("__call__", &ArangePrimAdapter::Call, "Call Arange op.");
    m->def("pyboost_arange", &mindspore::pynative::Pyboost_Arange, "Encrypt the data.");
    (void)py::class_<ArgMaxExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ArgMaxExtPrimAdapter>>(
      *m, "ArgMaxExtPrim_")
      .def(py::init<>())
      .def("__call__", &ArgMaxExtPrimAdapter::Call, "Call ArgMaxExt op.");
    m->def("pyboost_argmax_ext", &mindspore::pynative::Pyboost_ArgMaxExt, "Encrypt the data.");
    (void)py::class_<ArgMaxWithValuePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ArgMaxWithValuePrimAdapter>>(
      *m, "ArgMaxWithValuePrim_")
      .def(py::init<>())
      .def("__call__", &ArgMaxWithValuePrimAdapter::Call, "Call ArgMaxWithValue op.");
    m->def("pyboost_argmax_with_value", &mindspore::pynative::Pyboost_ArgMaxWithValue, "Encrypt the data.");
    (void)py::class_<ArgMinWithValuePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ArgMinWithValuePrimAdapter>>(
      *m, "ArgMinWithValuePrim_")
      .def(py::init<>())
      .def("__call__", &ArgMinWithValuePrimAdapter::Call, "Call ArgMinWithValue op.");
    m->def("pyboost_argmin_with_value", &mindspore::pynative::Pyboost_ArgMinWithValue, "Encrypt the data.");
    (void)py::class_<Atan2ExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<Atan2ExtPrimAdapter>>(
      *m, "Atan2ExtPrim_")
      .def(py::init<>())
      .def("__call__", &Atan2ExtPrimAdapter::Call, "Call Atan2Ext op.");
    m->def("pyboost_atan2_ext", &mindspore::pynative::Pyboost_Atan2Ext, "Encrypt the data.");
    (void)py::class_<AvgPool2DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AvgPool2DGradPrimAdapter>>(
      *m, "AvgPool2DGradPrim_")
      .def(py::init<>())
      .def("__call__", &AvgPool2DGradPrimAdapter::Call, "Call AvgPool2DGrad op.");
    m->def("pyboost_avg_pool2d_grad", &mindspore::pynative::Pyboost_AvgPool2DGrad, "Encrypt the data.");
    (void)py::class_<AvgPool2DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<AvgPool2DPrimAdapter>>(
      *m, "AvgPool2DPrim_")
      .def(py::init<>())
      .def("__call__", &AvgPool2DPrimAdapter::Call, "Call AvgPool2D op.");
    m->def("pyboost_avg_pool2d", &mindspore::pynative::Pyboost_AvgPool2D, "Encrypt the data.");
    (void)py::class_<BatchMatMulPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BatchMatMulPrimAdapter>>(
      *m, "BatchMatMulPrim_")
      .def(py::init<>())
      .def("__call__", &BatchMatMulPrimAdapter::Call, "Call BatchMatMul op.");
    m->def("pyboost_batch_mat_mul", &mindspore::pynative::Pyboost_BatchMatMul, "Encrypt the data.");
    (void)py::class_<BatchNormExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BatchNormExtPrimAdapter>>(
      *m, "BatchNormExtPrim_")
      .def(py::init<>())
      .def("__call__", &BatchNormExtPrimAdapter::Call, "Call BatchNormExt op.");
    m->def("pyboost_batch_norm_ext", &mindspore::pynative::Pyboost_BatchNormExt, "Encrypt the data.");
    (void)py::class_<BatchNormGradExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BatchNormGradExtPrimAdapter>>(
      *m, "BatchNormGradExtPrim_")
      .def(py::init<>())
      .def("__call__", &BatchNormGradExtPrimAdapter::Call, "Call BatchNormGradExt op.");
    m->def("pyboost_batch_norm_grad_ext", &mindspore::pynative::Pyboost_BatchNormGradExt, "Encrypt the data.");
    (void)py::class_<BinaryCrossEntropyGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BinaryCrossEntropyGradPrimAdapter>>(
      *m, "BinaryCrossEntropyGradPrim_")
      .def(py::init<>())
      .def("__call__", &BinaryCrossEntropyGradPrimAdapter::Call, "Call BinaryCrossEntropyGrad op.");
    m->def("pyboost_binary_cross_entropy_grad", &mindspore::pynative::Pyboost_BinaryCrossEntropyGrad, "Encrypt the data.");
    (void)py::class_<BinaryCrossEntropyPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BinaryCrossEntropyPrimAdapter>>(
      *m, "BinaryCrossEntropyPrim_")
      .def(py::init<>())
      .def("__call__", &BinaryCrossEntropyPrimAdapter::Call, "Call BinaryCrossEntropy op.");
    m->def("pyboost_binary_cross_entropy", &mindspore::pynative::Pyboost_BinaryCrossEntropy, "Encrypt the data.");
    (void)py::class_<BinaryCrossEntropyWithLogitsBackwardPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BinaryCrossEntropyWithLogitsBackwardPrimAdapter>>(
      *m, "BinaryCrossEntropyWithLogitsBackwardPrim_")
      .def(py::init<>())
      .def("__call__", &BinaryCrossEntropyWithLogitsBackwardPrimAdapter::Call, "Call BinaryCrossEntropyWithLogitsBackward op.");
    m->def("pyboost_binary_cross_entropy_with_logits_backward", &mindspore::pynative::Pyboost_BinaryCrossEntropyWithLogitsBackward, "Encrypt the data.");
    (void)py::class_<BCEWithLogitsLossPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BCEWithLogitsLossPrimAdapter>>(
      *m, "BCEWithLogitsLossPrim_")
      .def(py::init<>())
      .def("__call__", &BCEWithLogitsLossPrimAdapter::Call, "Call BCEWithLogitsLoss op.");
    m->def("pyboost_binary_cross_entropy_with_logits", &mindspore::pynative::Pyboost_BCEWithLogitsLoss, "Encrypt the data.");
    (void)py::class_<BatchMatMulExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BatchMatMulExtPrimAdapter>>(
      *m, "BatchMatMulExtPrim_")
      .def(py::init<>())
      .def("__call__", &BatchMatMulExtPrimAdapter::Call, "Call BatchMatMulExt op.");
    m->def("pyboost_bmm_ext", &mindspore::pynative::Pyboost_BatchMatMulExt, "Encrypt the data.");
    (void)py::class_<BroadcastToPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<BroadcastToPrimAdapter>>(
      *m, "BroadcastToPrim_")
      .def(py::init<>())
      .def("__call__", &BroadcastToPrimAdapter::Call, "Call BroadcastTo op.");
    m->def("pyboost_broadcast_to", &mindspore::pynative::Pyboost_BroadcastTo, "Encrypt the data.");
    (void)py::class_<CastPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<CastPrimAdapter>>(
      *m, "CastPrim_")
      .def(py::init<>())
      .def("__call__", &CastPrimAdapter::Call, "Call Cast op.");
    m->def("pyboost_cast", &mindspore::pynative::Pyboost_Cast, "Encrypt the data.");
    (void)py::class_<CeilPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<CeilPrimAdapter>>(
      *m, "CeilPrim_")
      .def(py::init<>())
      .def("__call__", &CeilPrimAdapter::Call, "Call Ceil op.");
    m->def("pyboost_ceil", &mindspore::pynative::Pyboost_Ceil, "Encrypt the data.");
    (void)py::class_<ChunkPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ChunkPrimAdapter>>(
      *m, "ChunkPrim_")
      .def(py::init<>())
      .def("__call__", &ChunkPrimAdapter::Call, "Call Chunk op.");
    m->def("pyboost_chunk", &mindspore::pynative::Pyboost_Chunk, "Encrypt the data.");
    (void)py::class_<ClampScalarPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ClampScalarPrimAdapter>>(
      *m, "ClampScalarPrim_")
      .def(py::init<>())
      .def("__call__", &ClampScalarPrimAdapter::Call, "Call ClampScalar op.");
    m->def("pyboost_clamp_scalar", &mindspore::pynative::Pyboost_ClampScalar, "Encrypt the data.");
    (void)py::class_<ClampTensorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ClampTensorPrimAdapter>>(
      *m, "ClampTensorPrim_")
      .def(py::init<>())
      .def("__call__", &ClampTensorPrimAdapter::Call, "Call ClampTensor op.");
    m->def("pyboost_clamp_tensor", &mindspore::pynative::Pyboost_ClampTensor, "Encrypt the data.");
    (void)py::class_<Col2ImExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<Col2ImExtPrimAdapter>>(
      *m, "Col2ImExtPrim_")
      .def(py::init<>())
      .def("__call__", &Col2ImExtPrimAdapter::Call, "Call Col2ImExt op.");
    m->def("pyboost_col2im_ext", &mindspore::pynative::Pyboost_Col2ImExt, "Encrypt the data.");
    (void)py::class_<Col2ImGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<Col2ImGradPrimAdapter>>(
      *m, "Col2ImGradPrim_")
      .def(py::init<>())
      .def("__call__", &Col2ImGradPrimAdapter::Call, "Call Col2ImGrad op.");
    m->def("pyboost_col2im_grad", &mindspore::pynative::Pyboost_Col2ImGrad, "Encrypt the data.");
    (void)py::class_<ConcatPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ConcatPrimAdapter>>(
      *m, "ConcatPrim_")
      .def(py::init<>())
      .def("__call__", &ConcatPrimAdapter::Call, "Call Concat op.");
    m->def("pyboost_concat", &mindspore::pynative::Pyboost_Concat, "Encrypt the data.");
    (void)py::class_<ConstantPadNDPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ConstantPadNDPrimAdapter>>(
      *m, "ConstantPadNDPrim_")
      .def(py::init<>())
      .def("__call__", &ConstantPadNDPrimAdapter::Call, "Call ConstantPadND op.");
    m->def("pyboost_constant_pad_nd", &mindspore::pynative::Pyboost_ConstantPadND, "Encrypt the data.");
    (void)py::class_<ContiguousPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ContiguousPrimAdapter>>(
      *m, "ContiguousPrim_")
      .def(py::init<>())
      .def("__call__", &ContiguousPrimAdapter::Call, "Call Contiguous op.");
    m->def("pyboost_contiguous", &mindspore::pynative::Pyboost_Contiguous, "Encrypt the data.");
    (void)py::class_<ConvolutionGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ConvolutionGradPrimAdapter>>(
      *m, "ConvolutionGradPrim_")
      .def(py::init<>())
      .def("__call__", &ConvolutionGradPrimAdapter::Call, "Call ConvolutionGrad op.");
    m->def("pyboost_convolution_grad", &mindspore::pynative::Pyboost_ConvolutionGrad, "Encrypt the data.");
    (void)py::class_<ConvolutionPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ConvolutionPrimAdapter>>(
      *m, "ConvolutionPrim_")
      .def(py::init<>())
      .def("__call__", &ConvolutionPrimAdapter::Call, "Call Convolution op.");
    m->def("pyboost_convolution", &mindspore::pynative::Pyboost_Convolution, "Encrypt the data.");
    (void)py::class_<CopyPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<CopyPrimAdapter>>(
      *m, "CopyPrim_")
      .def(py::init<>())
      .def("__call__", &CopyPrimAdapter::Call, "Call Copy op.");
    m->def("pyboost_copy", &mindspore::pynative::Pyboost_Copy, "Encrypt the data.");
    (void)py::class_<CosPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<CosPrimAdapter>>(
      *m, "CosPrim_")
      .def(py::init<>())
      .def("__call__", &CosPrimAdapter::Call, "Call Cos op.");
    m->def("pyboost_cos", &mindspore::pynative::Pyboost_Cos, "Encrypt the data.");
    (void)py::class_<CumsumExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<CumsumExtPrimAdapter>>(
      *m, "CumsumExtPrim_")
      .def(py::init<>())
      .def("__call__", &CumsumExtPrimAdapter::Call, "Call CumsumExt op.");
    m->def("pyboost_cumsum_ext", &mindspore::pynative::Pyboost_CumsumExt, "Encrypt the data.");
    (void)py::class_<DensePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DensePrimAdapter>>(
      *m, "DensePrim_")
      .def(py::init<>())
      .def("__call__", &DensePrimAdapter::Call, "Call Dense op.");
    m->def("pyboost_dense", &mindspore::pynative::Pyboost_Dense, "Encrypt the data.");
    (void)py::class_<DivPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DivPrimAdapter>>(
      *m, "DivPrim_")
      .def(py::init<>())
      .def("__call__", &DivPrimAdapter::Call, "Call Div op.");
    m->def("pyboost_div", &mindspore::pynative::Pyboost_Div, "Encrypt the data.");
    (void)py::class_<DivModPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DivModPrimAdapter>>(
      *m, "DivModPrim_")
      .def(py::init<>())
      .def("__call__", &DivModPrimAdapter::Call, "Call DivMod op.");
    m->def("pyboost_divmod", &mindspore::pynative::Pyboost_DivMod, "Encrypt the data.");
    (void)py::class_<DotPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DotPrimAdapter>>(
      *m, "DotPrim_")
      .def(py::init<>())
      .def("__call__", &DotPrimAdapter::Call, "Call Dot op.");
    m->def("pyboost_dot", &mindspore::pynative::Pyboost_Dot, "Encrypt the data.");
    (void)py::class_<DropoutDoMaskExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DropoutDoMaskExtPrimAdapter>>(
      *m, "DropoutDoMaskExtPrim_")
      .def(py::init<>())
      .def("__call__", &DropoutDoMaskExtPrimAdapter::Call, "Call DropoutDoMaskExt op.");
    m->def("pyboost_dropout_do_mask_ext", &mindspore::pynative::Pyboost_DropoutDoMaskExt, "Encrypt the data.");
    (void)py::class_<DropoutExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DropoutExtPrimAdapter>>(
      *m, "DropoutExtPrim_")
      .def(py::init<>())
      .def("__call__", &DropoutExtPrimAdapter::Call, "Call DropoutExt op.");
    m->def("pyboost_dropout_ext", &mindspore::pynative::Pyboost_DropoutExt, "Encrypt the data.");
    (void)py::class_<DropoutGenMaskExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DropoutGenMaskExtPrimAdapter>>(
      *m, "DropoutGenMaskExtPrim_")
      .def(py::init<>())
      .def("__call__", &DropoutGenMaskExtPrimAdapter::Call, "Call DropoutGenMaskExt op.");
    m->def("pyboost_dropout_gen_mask_ext", &mindspore::pynative::Pyboost_DropoutGenMaskExt, "Encrypt the data.");
    (void)py::class_<DropoutGradExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DropoutGradExtPrimAdapter>>(
      *m, "DropoutGradExtPrim_")
      .def(py::init<>())
      .def("__call__", &DropoutGradExtPrimAdapter::Call, "Call DropoutGradExt op.");
    m->def("pyboost_dropout_grad_ext", &mindspore::pynative::Pyboost_DropoutGradExt, "Encrypt the data.");
    (void)py::class_<EluExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EluExtPrimAdapter>>(
      *m, "EluExtPrim_")
      .def(py::init<>())
      .def("__call__", &EluExtPrimAdapter::Call, "Call EluExt op.");
    m->def("pyboost_elu_ext", &mindspore::pynative::Pyboost_EluExt, "Encrypt the data.");
    (void)py::class_<EluGradExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EluGradExtPrimAdapter>>(
      *m, "EluGradExtPrim_")
      .def(py::init<>())
      .def("__call__", &EluGradExtPrimAdapter::Call, "Call EluGradExt op.");
    m->def("pyboost_elu_grad_ext", &mindspore::pynative::Pyboost_EluGradExt, "Encrypt the data.");
    (void)py::class_<EluPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EluPrimAdapter>>(
      *m, "EluPrim_")
      .def(py::init<>())
      .def("__call__", &EluPrimAdapter::Call, "Call Elu op.");
    m->def("pyboost_elu", &mindspore::pynative::Pyboost_Elu, "Encrypt the data.");
    (void)py::class_<EmbeddingDenseBackwardPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EmbeddingDenseBackwardPrimAdapter>>(
      *m, "EmbeddingDenseBackwardPrim_")
      .def(py::init<>())
      .def("__call__", &EmbeddingDenseBackwardPrimAdapter::Call, "Call EmbeddingDenseBackward op.");
    m->def("pyboost_embedding_dense_backward", &mindspore::pynative::Pyboost_EmbeddingDenseBackward, "Encrypt the data.");
    (void)py::class_<EmbeddingPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EmbeddingPrimAdapter>>(
      *m, "EmbeddingPrim_")
      .def(py::init<>())
      .def("__call__", &EmbeddingPrimAdapter::Call, "Call Embedding op.");
    m->def("pyboost_embedding", &mindspore::pynative::Pyboost_Embedding, "Encrypt the data.");
    (void)py::class_<EqualPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EqualPrimAdapter>>(
      *m, "EqualPrim_")
      .def(py::init<>())
      .def("__call__", &EqualPrimAdapter::Call, "Call Equal op.");
    m->def("pyboost_equal", &mindspore::pynative::Pyboost_Equal, "Encrypt the data.");
    (void)py::class_<ErfPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ErfPrimAdapter>>(
      *m, "ErfPrim_")
      .def(py::init<>())
      .def("__call__", &ErfPrimAdapter::Call, "Call Erf op.");
    m->def("pyboost_erf", &mindspore::pynative::Pyboost_Erf, "Encrypt the data.");
    (void)py::class_<ErfinvPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ErfinvPrimAdapter>>(
      *m, "ErfinvPrim_")
      .def(py::init<>())
      .def("__call__", &ErfinvPrimAdapter::Call, "Call Erfinv op.");
    m->def("pyboost_erfinv", &mindspore::pynative::Pyboost_Erfinv, "Encrypt the data.");
    (void)py::class_<ExpPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ExpPrimAdapter>>(
      *m, "ExpPrim_")
      .def(py::init<>())
      .def("__call__", &ExpPrimAdapter::Call, "Call Exp op.");
    m->def("pyboost_exp", &mindspore::pynative::Pyboost_Exp, "Encrypt the data.");
    (void)py::class_<ExpandDimsPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ExpandDimsPrimAdapter>>(
      *m, "ExpandDimsPrim_")
      .def(py::init<>())
      .def("__call__", &ExpandDimsPrimAdapter::Call, "Call ExpandDims op.");
    m->def("pyboost_expand_dims", &mindspore::pynative::Pyboost_ExpandDims, "Encrypt the data.");
    (void)py::class_<EyePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<EyePrimAdapter>>(
      *m, "EyePrim_")
      .def(py::init<>())
      .def("__call__", &EyePrimAdapter::Call, "Call Eye op.");
    m->def("pyboost_eye", &mindspore::pynative::Pyboost_Eye, "Encrypt the data.");
    (void)py::class_<FFNExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FFNExtPrimAdapter>>(
      *m, "FFNExtPrim_")
      .def(py::init<>())
      .def("__call__", &FFNExtPrimAdapter::Call, "Call FFNExt op.");
    m->def("pyboost_ffn_ext", &mindspore::pynative::Pyboost_FFNExt, "Encrypt the data.");
    (void)py::class_<FillScalarPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FillScalarPrimAdapter>>(
      *m, "FillScalarPrim_")
      .def(py::init<>())
      .def("__call__", &FillScalarPrimAdapter::Call, "Call FillScalar op.");
    m->def("pyboost_fill_scalar", &mindspore::pynative::Pyboost_FillScalar, "Encrypt the data.");
    (void)py::class_<FillTensorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FillTensorPrimAdapter>>(
      *m, "FillTensorPrim_")
      .def(py::init<>())
      .def("__call__", &FillTensorPrimAdapter::Call, "Call FillTensor op.");
    m->def("pyboost_fill_tensor", &mindspore::pynative::Pyboost_FillTensor, "Encrypt the data.");
    (void)py::class_<FlashAttentionScoreGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FlashAttentionScoreGradPrimAdapter>>(
      *m, "FlashAttentionScoreGradPrim_")
      .def(py::init<>())
      .def("__call__", &FlashAttentionScoreGradPrimAdapter::Call, "Call FlashAttentionScoreGrad op.");
    m->def("pyboost_flash_attention_score_grad", &mindspore::pynative::Pyboost_FlashAttentionScoreGrad, "Encrypt the data.");
    (void)py::class_<FlashAttentionScorePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FlashAttentionScorePrimAdapter>>(
      *m, "FlashAttentionScorePrim_")
      .def(py::init<>())
      .def("__call__", &FlashAttentionScorePrimAdapter::Call, "Call FlashAttentionScore op.");
    m->def("pyboost_flash_attention_score", &mindspore::pynative::Pyboost_FlashAttentionScore, "Encrypt the data.");
    (void)py::class_<FlattenExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FlattenExtPrimAdapter>>(
      *m, "FlattenExtPrim_")
      .def(py::init<>())
      .def("__call__", &FlattenExtPrimAdapter::Call, "Call FlattenExt op.");
    m->def("pyboost_flatten_ext", &mindspore::pynative::Pyboost_FlattenExt, "Encrypt the data.");
    (void)py::class_<FloorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FloorPrimAdapter>>(
      *m, "FloorPrim_")
      .def(py::init<>())
      .def("__call__", &FloorPrimAdapter::Call, "Call Floor op.");
    m->def("pyboost_floor", &mindspore::pynative::Pyboost_Floor, "Encrypt the data.");
    (void)py::class_<GatherDGradV2PrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GatherDGradV2PrimAdapter>>(
      *m, "GatherDGradV2Prim_")
      .def(py::init<>())
      .def("__call__", &GatherDGradV2PrimAdapter::Call, "Call GatherDGradV2 op.");
    m->def("pyboost_gather_d_grad_v2", &mindspore::pynative::Pyboost_GatherDGradV2, "Encrypt the data.");
    (void)py::class_<GatherDPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GatherDPrimAdapter>>(
      *m, "GatherDPrim_")
      .def(py::init<>())
      .def("__call__", &GatherDPrimAdapter::Call, "Call GatherD op.");
    m->def("pyboost_gather_d", &mindspore::pynative::Pyboost_GatherD, "Encrypt the data.");
    (void)py::class_<GeLUGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GeLUGradPrimAdapter>>(
      *m, "GeLUGradPrim_")
      .def(py::init<>())
      .def("__call__", &GeLUGradPrimAdapter::Call, "Call GeLUGrad op.");
    m->def("pyboost_gelu_grad", &mindspore::pynative::Pyboost_GeLUGrad, "Encrypt the data.");
    (void)py::class_<GeLUPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GeLUPrimAdapter>>(
      *m, "GeLUPrim_")
      .def(py::init<>())
      .def("__call__", &GeLUPrimAdapter::Call, "Call GeLU op.");
    m->def("pyboost_gelu", &mindspore::pynative::Pyboost_GeLU, "Encrypt the data.");
    (void)py::class_<GeneratorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GeneratorPrimAdapter>>(
      *m, "GeneratorPrim_")
      .def(py::init<>())
      .def("__call__", &GeneratorPrimAdapter::Call, "Call Generator op.");
    m->def("pyboost_generator", &mindspore::pynative::Pyboost_Generator, "Encrypt the data.");
    (void)py::class_<GreaterEqualPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GreaterEqualPrimAdapter>>(
      *m, "GreaterEqualPrim_")
      .def(py::init<>())
      .def("__call__", &GreaterEqualPrimAdapter::Call, "Call GreaterEqual op.");
    m->def("pyboost_greater_equal", &mindspore::pynative::Pyboost_GreaterEqual, "Encrypt the data.");
    (void)py::class_<GreaterPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GreaterPrimAdapter>>(
      *m, "GreaterPrim_")
      .def(py::init<>())
      .def("__call__", &GreaterPrimAdapter::Call, "Call Greater op.");
    m->def("pyboost_greater", &mindspore::pynative::Pyboost_Greater, "Encrypt the data.");
    (void)py::class_<GridSampler2DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GridSampler2DGradPrimAdapter>>(
      *m, "GridSampler2DGradPrim_")
      .def(py::init<>())
      .def("__call__", &GridSampler2DGradPrimAdapter::Call, "Call GridSampler2DGrad op.");
    m->def("pyboost_grid_sampler_2d_grad", &mindspore::pynative::Pyboost_GridSampler2DGrad, "Encrypt the data.");
    (void)py::class_<GridSampler2DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GridSampler2DPrimAdapter>>(
      *m, "GridSampler2DPrim_")
      .def(py::init<>())
      .def("__call__", &GridSampler2DPrimAdapter::Call, "Call GridSampler2D op.");
    m->def("pyboost_grid_sampler_2d", &mindspore::pynative::Pyboost_GridSampler2D, "Encrypt the data.");
    (void)py::class_<GridSampler3DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GridSampler3DGradPrimAdapter>>(
      *m, "GridSampler3DGradPrim_")
      .def(py::init<>())
      .def("__call__", &GridSampler3DGradPrimAdapter::Call, "Call GridSampler3DGrad op.");
    m->def("pyboost_grid_sampler_3d_grad", &mindspore::pynative::Pyboost_GridSampler3DGrad, "Encrypt the data.");
    (void)py::class_<GridSampler3DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GridSampler3DPrimAdapter>>(
      *m, "GridSampler3DPrim_")
      .def(py::init<>())
      .def("__call__", &GridSampler3DPrimAdapter::Call, "Call GridSampler3D op.");
    m->def("pyboost_grid_sampler_3d", &mindspore::pynative::Pyboost_GridSampler3D, "Encrypt the data.");
    (void)py::class_<GroupNormGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GroupNormGradPrimAdapter>>(
      *m, "GroupNormGradPrim_")
      .def(py::init<>())
      .def("__call__", &GroupNormGradPrimAdapter::Call, "Call GroupNormGrad op.");
    m->def("pyboost_group_norm_grad", &mindspore::pynative::Pyboost_GroupNormGrad, "Encrypt the data.");
    (void)py::class_<GroupNormPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GroupNormPrimAdapter>>(
      *m, "GroupNormPrim_")
      .def(py::init<>())
      .def("__call__", &GroupNormPrimAdapter::Call, "Call GroupNorm op.");
    m->def("pyboost_group_norm", &mindspore::pynative::Pyboost_GroupNorm, "Encrypt the data.");
    (void)py::class_<IdentityPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<IdentityPrimAdapter>>(
      *m, "IdentityPrim_")
      .def(py::init<>())
      .def("__call__", &IdentityPrimAdapter::Call, "Call Identity op.");
    m->def("pyboost_identity", &mindspore::pynative::Pyboost_Identity, "Encrypt the data.");
    (void)py::class_<Im2ColExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<Im2ColExtPrimAdapter>>(
      *m, "Im2ColExtPrim_")
      .def(py::init<>())
      .def("__call__", &Im2ColExtPrimAdapter::Call, "Call Im2ColExt op.");
    m->def("pyboost_im2col_ext", &mindspore::pynative::Pyboost_Im2ColExt, "Encrypt the data.");
    (void)py::class_<IndexAddExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<IndexAddExtPrimAdapter>>(
      *m, "IndexAddExtPrim_")
      .def(py::init<>())
      .def("__call__", &IndexAddExtPrimAdapter::Call, "Call IndexAddExt op.");
    m->def("pyboost_index_add_ext", &mindspore::pynative::Pyboost_IndexAddExt, "Encrypt the data.");
    (void)py::class_<IndexSelectPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<IndexSelectPrimAdapter>>(
      *m, "IndexSelectPrim_")
      .def(py::init<>())
      .def("__call__", &IndexSelectPrimAdapter::Call, "Call IndexSelect op.");
    m->def("pyboost_index_select", &mindspore::pynative::Pyboost_IndexSelect, "Encrypt the data.");
    (void)py::class_<IsClosePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<IsClosePrimAdapter>>(
      *m, "IsClosePrim_")
      .def(py::init<>())
      .def("__call__", &IsClosePrimAdapter::Call, "Call IsClose op.");
    m->def("pyboost_isclose", &mindspore::pynative::Pyboost_IsClose, "Encrypt the data.");
    (void)py::class_<IsFinitePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<IsFinitePrimAdapter>>(
      *m, "IsFinitePrim_")
      .def(py::init<>())
      .def("__call__", &IsFinitePrimAdapter::Call, "Call IsFinite op.");
    m->def("pyboost_isfinite", &mindspore::pynative::Pyboost_IsFinite, "Encrypt the data.");
    (void)py::class_<LayerNormExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LayerNormExtPrimAdapter>>(
      *m, "LayerNormExtPrim_")
      .def(py::init<>())
      .def("__call__", &LayerNormExtPrimAdapter::Call, "Call LayerNormExt op.");
    m->def("pyboost_layer_norm_ext", &mindspore::pynative::Pyboost_LayerNormExt, "Encrypt the data.");
    (void)py::class_<LayerNormGradExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LayerNormGradExtPrimAdapter>>(
      *m, "LayerNormGradExtPrim_")
      .def(py::init<>())
      .def("__call__", &LayerNormGradExtPrimAdapter::Call, "Call LayerNormGradExt op.");
    m->def("pyboost_layer_norm_grad_ext", &mindspore::pynative::Pyboost_LayerNormGradExt, "Encrypt the data.");
    (void)py::class_<LeakyReLUExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LeakyReLUExtPrimAdapter>>(
      *m, "LeakyReLUExtPrim_")
      .def(py::init<>())
      .def("__call__", &LeakyReLUExtPrimAdapter::Call, "Call LeakyReLUExt op.");
    m->def("pyboost_leaky_relu_ext", &mindspore::pynative::Pyboost_LeakyReLUExt, "Encrypt the data.");
    (void)py::class_<LeakyReLUGradExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LeakyReLUGradExtPrimAdapter>>(
      *m, "LeakyReLUGradExtPrim_")
      .def(py::init<>())
      .def("__call__", &LeakyReLUGradExtPrimAdapter::Call, "Call LeakyReLUGradExt op.");
    m->def("pyboost_leaky_relu_grad_ext", &mindspore::pynative::Pyboost_LeakyReLUGradExt, "Encrypt the data.");
    (void)py::class_<LessEqualPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LessEqualPrimAdapter>>(
      *m, "LessEqualPrim_")
      .def(py::init<>())
      .def("__call__", &LessEqualPrimAdapter::Call, "Call LessEqual op.");
    m->def("pyboost_less_equal", &mindspore::pynative::Pyboost_LessEqual, "Encrypt the data.");
    (void)py::class_<LessPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LessPrimAdapter>>(
      *m, "LessPrim_")
      .def(py::init<>())
      .def("__call__", &LessPrimAdapter::Call, "Call Less op.");
    m->def("pyboost_less", &mindspore::pynative::Pyboost_Less, "Encrypt the data.");
    (void)py::class_<LinSpaceExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LinSpaceExtPrimAdapter>>(
      *m, "LinSpaceExtPrim_")
      .def(py::init<>())
      .def("__call__", &LinSpaceExtPrimAdapter::Call, "Call LinSpaceExt op.");
    m->def("pyboost_lin_space_ext", &mindspore::pynative::Pyboost_LinSpaceExt, "Encrypt the data.");
    (void)py::class_<LogPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LogPrimAdapter>>(
      *m, "LogPrim_")
      .def(py::init<>())
      .def("__call__", &LogPrimAdapter::Call, "Call Log op.");
    m->def("pyboost_log", &mindspore::pynative::Pyboost_Log, "Encrypt the data.");
    (void)py::class_<LogicalAndPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LogicalAndPrimAdapter>>(
      *m, "LogicalAndPrim_")
      .def(py::init<>())
      .def("__call__", &LogicalAndPrimAdapter::Call, "Call LogicalAnd op.");
    m->def("pyboost_logical_and", &mindspore::pynative::Pyboost_LogicalAnd, "Encrypt the data.");
    (void)py::class_<LogicalNotPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LogicalNotPrimAdapter>>(
      *m, "LogicalNotPrim_")
      .def(py::init<>())
      .def("__call__", &LogicalNotPrimAdapter::Call, "Call LogicalNot op.");
    m->def("pyboost_logical_not", &mindspore::pynative::Pyboost_LogicalNot, "Encrypt the data.");
    (void)py::class_<LogicalOrPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<LogicalOrPrimAdapter>>(
      *m, "LogicalOrPrim_")
      .def(py::init<>())
      .def("__call__", &LogicalOrPrimAdapter::Call, "Call LogicalOr op.");
    m->def("pyboost_logical_or", &mindspore::pynative::Pyboost_LogicalOr, "Encrypt the data.");
    (void)py::class_<MaskedFillPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaskedFillPrimAdapter>>(
      *m, "MaskedFillPrim_")
      .def(py::init<>())
      .def("__call__", &MaskedFillPrimAdapter::Call, "Call MaskedFill op.");
    m->def("pyboost_masked_fill", &mindspore::pynative::Pyboost_MaskedFill, "Encrypt the data.");
    (void)py::class_<MatMulExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MatMulExtPrimAdapter>>(
      *m, "MatMulExtPrim_")
      .def(py::init<>())
      .def("__call__", &MatMulExtPrimAdapter::Call, "Call MatMulExt op.");
    m->def("pyboost_matmul_ext", &mindspore::pynative::Pyboost_MatMulExt, "Encrypt the data.");
    (void)py::class_<MatMulPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MatMulPrimAdapter>>(
      *m, "MatMulPrim_")
      .def(py::init<>())
      .def("__call__", &MatMulPrimAdapter::Call, "Call MatMul op.");
    m->def("pyboost_matmul", &mindspore::pynative::Pyboost_MatMul, "Encrypt the data.");
    (void)py::class_<MatrixInverseExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MatrixInverseExtPrimAdapter>>(
      *m, "MatrixInverseExtPrim_")
      .def(py::init<>())
      .def("__call__", &MatrixInverseExtPrimAdapter::Call, "Call MatrixInverseExt op.");
    m->def("pyboost_matrix_inverse_ext", &mindspore::pynative::Pyboost_MatrixInverseExt, "Encrypt the data.");
    (void)py::class_<MaxPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaxPrimAdapter>>(
      *m, "MaxPrim_")
      .def(py::init<>())
      .def("__call__", &MaxPrimAdapter::Call, "Call Max op.");
    m->def("pyboost_max", &mindspore::pynative::Pyboost_Max, "Encrypt the data.");
    (void)py::class_<MaxPoolGradWithIndicesPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaxPoolGradWithIndicesPrimAdapter>>(
      *m, "MaxPoolGradWithIndicesPrim_")
      .def(py::init<>())
      .def("__call__", &MaxPoolGradWithIndicesPrimAdapter::Call, "Call MaxPoolGradWithIndices op.");
    m->def("pyboost_max_pool_grad_with_indices", &mindspore::pynative::Pyboost_MaxPoolGradWithIndices, "Encrypt the data.");
    (void)py::class_<MaxPoolGradWithMaskPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaxPoolGradWithMaskPrimAdapter>>(
      *m, "MaxPoolGradWithMaskPrim_")
      .def(py::init<>())
      .def("__call__", &MaxPoolGradWithMaskPrimAdapter::Call, "Call MaxPoolGradWithMask op.");
    m->def("pyboost_max_pool_grad_with_mask", &mindspore::pynative::Pyboost_MaxPoolGradWithMask, "Encrypt the data.");
    (void)py::class_<MaxPoolWithIndicesPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaxPoolWithIndicesPrimAdapter>>(
      *m, "MaxPoolWithIndicesPrim_")
      .def(py::init<>())
      .def("__call__", &MaxPoolWithIndicesPrimAdapter::Call, "Call MaxPoolWithIndices op.");
    m->def("pyboost_max_pool_with_indices", &mindspore::pynative::Pyboost_MaxPoolWithIndices, "Encrypt the data.");
    (void)py::class_<MaxPoolWithMaskPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaxPoolWithMaskPrimAdapter>>(
      *m, "MaxPoolWithMaskPrim_")
      .def(py::init<>())
      .def("__call__", &MaxPoolWithMaskPrimAdapter::Call, "Call MaxPoolWithMask op.");
    m->def("pyboost_max_pool_with_mask", &mindspore::pynative::Pyboost_MaxPoolWithMask, "Encrypt the data.");
    (void)py::class_<MaximumPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MaximumPrimAdapter>>(
      *m, "MaximumPrim_")
      .def(py::init<>())
      .def("__call__", &MaximumPrimAdapter::Call, "Call Maximum op.");
    m->def("pyboost_maximum", &mindspore::pynative::Pyboost_Maximum, "Encrypt the data.");
    (void)py::class_<MeanExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MeanExtPrimAdapter>>(
      *m, "MeanExtPrim_")
      .def(py::init<>())
      .def("__call__", &MeanExtPrimAdapter::Call, "Call MeanExt op.");
    m->def("pyboost_mean_ext", &mindspore::pynative::Pyboost_MeanExt, "Encrypt the data.");
    (void)py::class_<MinPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MinPrimAdapter>>(
      *m, "MinPrim_")
      .def(py::init<>())
      .def("__call__", &MinPrimAdapter::Call, "Call Min op.");
    m->def("pyboost_min", &mindspore::pynative::Pyboost_Min, "Encrypt the data.");
    (void)py::class_<MinimumPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MinimumPrimAdapter>>(
      *m, "MinimumPrim_")
      .def(py::init<>())
      .def("__call__", &MinimumPrimAdapter::Call, "Call Minimum op.");
    m->def("pyboost_minimum", &mindspore::pynative::Pyboost_Minimum, "Encrypt the data.");
    (void)py::class_<MulPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MulPrimAdapter>>(
      *m, "MulPrim_")
      .def(py::init<>())
      .def("__call__", &MulPrimAdapter::Call, "Call Mul op.");
    m->def("pyboost_mul", &mindspore::pynative::Pyboost_Mul, "Encrypt the data.");
    (void)py::class_<MvPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MvPrimAdapter>>(
      *m, "MvPrim_")
      .def(py::init<>())
      .def("__call__", &MvPrimAdapter::Call, "Call Mv op.");
    m->def("pyboost_mv", &mindspore::pynative::Pyboost_Mv, "Encrypt the data.");
    (void)py::class_<NegPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NegPrimAdapter>>(
      *m, "NegPrim_")
      .def(py::init<>())
      .def("__call__", &NegPrimAdapter::Call, "Call Neg op.");
    m->def("pyboost_neg", &mindspore::pynative::Pyboost_Neg, "Encrypt the data.");
    (void)py::class_<NonZeroExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NonZeroExtPrimAdapter>>(
      *m, "NonZeroExtPrim_")
      .def(py::init<>())
      .def("__call__", &NonZeroExtPrimAdapter::Call, "Call NonZeroExt op.");
    m->def("pyboost_non_zero_ext", &mindspore::pynative::Pyboost_NonZeroExt, "Encrypt the data.");
    (void)py::class_<NonZeroPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NonZeroPrimAdapter>>(
      *m, "NonZeroPrim_")
      .def(py::init<>())
      .def("__call__", &NonZeroPrimAdapter::Call, "Call NonZero op.");
    m->def("pyboost_non_zero", &mindspore::pynative::Pyboost_NonZero, "Encrypt the data.");
    (void)py::class_<NormPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NormPrimAdapter>>(
      *m, "NormPrim_")
      .def(py::init<>())
      .def("__call__", &NormPrimAdapter::Call, "Call Norm op.");
    m->def("pyboost_norm", &mindspore::pynative::Pyboost_Norm, "Encrypt the data.");
    (void)py::class_<NormalFloatFloatPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NormalFloatFloatPrimAdapter>>(
      *m, "NormalFloatFloatPrim_")
      .def(py::init<>())
      .def("__call__", &NormalFloatFloatPrimAdapter::Call, "Call NormalFloatFloat op.");
    m->def("pyboost_normal_float_float", &mindspore::pynative::Pyboost_NormalFloatFloat, "Encrypt the data.");
    (void)py::class_<NormalFloatTensorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NormalFloatTensorPrimAdapter>>(
      *m, "NormalFloatTensorPrim_")
      .def(py::init<>())
      .def("__call__", &NormalFloatTensorPrimAdapter::Call, "Call NormalFloatTensor op.");
    m->def("pyboost_normal_float_tensor", &mindspore::pynative::Pyboost_NormalFloatTensor, "Encrypt the data.");
    (void)py::class_<NormalTensorFloatPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NormalTensorFloatPrimAdapter>>(
      *m, "NormalTensorFloatPrim_")
      .def(py::init<>())
      .def("__call__", &NormalTensorFloatPrimAdapter::Call, "Call NormalTensorFloat op.");
    m->def("pyboost_normal_tensor_float", &mindspore::pynative::Pyboost_NormalTensorFloat, "Encrypt the data.");
    (void)py::class_<NormalTensorTensorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NormalTensorTensorPrimAdapter>>(
      *m, "NormalTensorTensorPrim_")
      .def(py::init<>())
      .def("__call__", &NormalTensorTensorPrimAdapter::Call, "Call NormalTensorTensor op.");
    m->def("pyboost_normal_tensor_tensor", &mindspore::pynative::Pyboost_NormalTensorTensor, "Encrypt the data.");
    (void)py::class_<NotEqualPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<NotEqualPrimAdapter>>(
      *m, "NotEqualPrim_")
      .def(py::init<>())
      .def("__call__", &NotEqualPrimAdapter::Call, "Call NotEqual op.");
    m->def("pyboost_not_equal", &mindspore::pynative::Pyboost_NotEqual, "Encrypt the data.");
    (void)py::class_<OneHotExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<OneHotExtPrimAdapter>>(
      *m, "OneHotExtPrim_")
      .def(py::init<>())
      .def("__call__", &OneHotExtPrimAdapter::Call, "Call OneHotExt op.");
    m->def("pyboost_one_hot_ext", &mindspore::pynative::Pyboost_OneHotExt, "Encrypt the data.");
    (void)py::class_<OnesLikeExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<OnesLikeExtPrimAdapter>>(
      *m, "OnesLikeExtPrim_")
      .def(py::init<>())
      .def("__call__", &OnesLikeExtPrimAdapter::Call, "Call OnesLikeExt op.");
    m->def("pyboost_ones_like_ext", &mindspore::pynative::Pyboost_OnesLikeExt, "Encrypt the data.");
    (void)py::class_<OnesPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<OnesPrimAdapter>>(
      *m, "OnesPrim_")
      .def(py::init<>())
      .def("__call__", &OnesPrimAdapter::Call, "Call Ones op.");
    m->def("pyboost_ones", &mindspore::pynative::Pyboost_Ones, "Encrypt the data.");
    (void)py::class_<PowPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<PowPrimAdapter>>(
      *m, "PowPrim_")
      .def(py::init<>())
      .def("__call__", &PowPrimAdapter::Call, "Call Pow op.");
    m->def("pyboost_pow", &mindspore::pynative::Pyboost_Pow, "Encrypt the data.");
    (void)py::class_<ProdExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ProdExtPrimAdapter>>(
      *m, "ProdExtPrim_")
      .def(py::init<>())
      .def("__call__", &ProdExtPrimAdapter::Call, "Call ProdExt op.");
    m->def("pyboost_prod_ext", &mindspore::pynative::Pyboost_ProdExt, "Encrypt the data.");
    (void)py::class_<RandExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RandExtPrimAdapter>>(
      *m, "RandExtPrim_")
      .def(py::init<>())
      .def("__call__", &RandExtPrimAdapter::Call, "Call RandExt op.");
    m->def("pyboost_rand_ext", &mindspore::pynative::Pyboost_RandExt, "Encrypt the data.");
    (void)py::class_<RandLikeExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RandLikeExtPrimAdapter>>(
      *m, "RandLikeExtPrim_")
      .def(py::init<>())
      .def("__call__", &RandLikeExtPrimAdapter::Call, "Call RandLikeExt op.");
    m->def("pyboost_rand_like_ext", &mindspore::pynative::Pyboost_RandLikeExt, "Encrypt the data.");
    (void)py::class_<ReciprocalPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReciprocalPrimAdapter>>(
      *m, "ReciprocalPrim_")
      .def(py::init<>())
      .def("__call__", &ReciprocalPrimAdapter::Call, "Call Reciprocal op.");
    m->def("pyboost_reciprocal", &mindspore::pynative::Pyboost_Reciprocal, "Encrypt the data.");
    (void)py::class_<ReduceAllPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReduceAllPrimAdapter>>(
      *m, "ReduceAllPrim_")
      .def(py::init<>())
      .def("__call__", &ReduceAllPrimAdapter::Call, "Call ReduceAll op.");
    m->def("pyboost_reduce_all", &mindspore::pynative::Pyboost_ReduceAll, "Encrypt the data.");
    (void)py::class_<ReduceAnyPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReduceAnyPrimAdapter>>(
      *m, "ReduceAnyPrim_")
      .def(py::init<>())
      .def("__call__", &ReduceAnyPrimAdapter::Call, "Call ReduceAny op.");
    m->def("pyboost_reduce_any", &mindspore::pynative::Pyboost_ReduceAny, "Encrypt the data.");
    (void)py::class_<ReflectionPad1DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReflectionPad1DGradPrimAdapter>>(
      *m, "ReflectionPad1DGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReflectionPad1DGradPrimAdapter::Call, "Call ReflectionPad1DGrad op.");
    m->def("pyboost_reflection_pad_1d_grad", &mindspore::pynative::Pyboost_ReflectionPad1DGrad, "Encrypt the data.");
    (void)py::class_<ReflectionPad1DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReflectionPad1DPrimAdapter>>(
      *m, "ReflectionPad1DPrim_")
      .def(py::init<>())
      .def("__call__", &ReflectionPad1DPrimAdapter::Call, "Call ReflectionPad1D op.");
    m->def("pyboost_reflection_pad_1d", &mindspore::pynative::Pyboost_ReflectionPad1D, "Encrypt the data.");
    (void)py::class_<ReflectionPad2DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReflectionPad2DGradPrimAdapter>>(
      *m, "ReflectionPad2DGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReflectionPad2DGradPrimAdapter::Call, "Call ReflectionPad2DGrad op.");
    m->def("pyboost_reflection_pad_2d_grad", &mindspore::pynative::Pyboost_ReflectionPad2DGrad, "Encrypt the data.");
    (void)py::class_<ReflectionPad2DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReflectionPad2DPrimAdapter>>(
      *m, "ReflectionPad2DPrim_")
      .def(py::init<>())
      .def("__call__", &ReflectionPad2DPrimAdapter::Call, "Call ReflectionPad2D op.");
    m->def("pyboost_reflection_pad_2d", &mindspore::pynative::Pyboost_ReflectionPad2D, "Encrypt the data.");
    (void)py::class_<ReflectionPad3DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReflectionPad3DGradPrimAdapter>>(
      *m, "ReflectionPad3DGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReflectionPad3DGradPrimAdapter::Call, "Call ReflectionPad3DGrad op.");
    m->def("pyboost_reflection_pad_3d_grad", &mindspore::pynative::Pyboost_ReflectionPad3DGrad, "Encrypt the data.");
    (void)py::class_<ReflectionPad3DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReflectionPad3DPrimAdapter>>(
      *m, "ReflectionPad3DPrim_")
      .def(py::init<>())
      .def("__call__", &ReflectionPad3DPrimAdapter::Call, "Call ReflectionPad3D op.");
    m->def("pyboost_reflection_pad_3d", &mindspore::pynative::Pyboost_ReflectionPad3D, "Encrypt the data.");
    (void)py::class_<ReluGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReluGradPrimAdapter>>(
      *m, "ReluGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReluGradPrimAdapter::Call, "Call ReluGrad op.");
    m->def("pyboost_relu_grad", &mindspore::pynative::Pyboost_ReluGrad, "Encrypt the data.");
    (void)py::class_<ReLUPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReLUPrimAdapter>>(
      *m, "ReLUPrim_")
      .def(py::init<>())
      .def("__call__", &ReLUPrimAdapter::Call, "Call ReLU op.");
    m->def("pyboost_relu", &mindspore::pynative::Pyboost_ReLU, "Encrypt the data.");
    (void)py::class_<RepeatInterleaveGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RepeatInterleaveGradPrimAdapter>>(
      *m, "RepeatInterleaveGradPrim_")
      .def(py::init<>())
      .def("__call__", &RepeatInterleaveGradPrimAdapter::Call, "Call RepeatInterleaveGrad op.");
    m->def("pyboost_repeat_interleave_grad", &mindspore::pynative::Pyboost_RepeatInterleaveGrad, "Encrypt the data.");
    (void)py::class_<RepeatInterleaveIntPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RepeatInterleaveIntPrimAdapter>>(
      *m, "RepeatInterleaveIntPrim_")
      .def(py::init<>())
      .def("__call__", &RepeatInterleaveIntPrimAdapter::Call, "Call RepeatInterleaveInt op.");
    m->def("pyboost_repeat_interleave_int", &mindspore::pynative::Pyboost_RepeatInterleaveInt, "Encrypt the data.");
    (void)py::class_<RepeatInterleaveTensorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RepeatInterleaveTensorPrimAdapter>>(
      *m, "RepeatInterleaveTensorPrim_")
      .def(py::init<>())
      .def("__call__", &RepeatInterleaveTensorPrimAdapter::Call, "Call RepeatInterleaveTensor op.");
    m->def("pyboost_repeat_interleave_tensor", &mindspore::pynative::Pyboost_RepeatInterleaveTensor, "Encrypt the data.");
    (void)py::class_<ReplicationPad1DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReplicationPad1DGradPrimAdapter>>(
      *m, "ReplicationPad1DGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReplicationPad1DGradPrimAdapter::Call, "Call ReplicationPad1DGrad op.");
    m->def("pyboost_replication_pad_1d_grad", &mindspore::pynative::Pyboost_ReplicationPad1DGrad, "Encrypt the data.");
    (void)py::class_<ReplicationPad1DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReplicationPad1DPrimAdapter>>(
      *m, "ReplicationPad1DPrim_")
      .def(py::init<>())
      .def("__call__", &ReplicationPad1DPrimAdapter::Call, "Call ReplicationPad1D op.");
    m->def("pyboost_replication_pad_1d", &mindspore::pynative::Pyboost_ReplicationPad1D, "Encrypt the data.");
    (void)py::class_<ReplicationPad2DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReplicationPad2DGradPrimAdapter>>(
      *m, "ReplicationPad2DGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReplicationPad2DGradPrimAdapter::Call, "Call ReplicationPad2DGrad op.");
    m->def("pyboost_replication_pad_2d_grad", &mindspore::pynative::Pyboost_ReplicationPad2DGrad, "Encrypt the data.");
    (void)py::class_<ReplicationPad2DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReplicationPad2DPrimAdapter>>(
      *m, "ReplicationPad2DPrim_")
      .def(py::init<>())
      .def("__call__", &ReplicationPad2DPrimAdapter::Call, "Call ReplicationPad2D op.");
    m->def("pyboost_replication_pad_2d", &mindspore::pynative::Pyboost_ReplicationPad2D, "Encrypt the data.");
    (void)py::class_<ReplicationPad3DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReplicationPad3DGradPrimAdapter>>(
      *m, "ReplicationPad3DGradPrim_")
      .def(py::init<>())
      .def("__call__", &ReplicationPad3DGradPrimAdapter::Call, "Call ReplicationPad3DGrad op.");
    m->def("pyboost_replication_pad_3d_grad", &mindspore::pynative::Pyboost_ReplicationPad3DGrad, "Encrypt the data.");
    (void)py::class_<ReplicationPad3DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReplicationPad3DPrimAdapter>>(
      *m, "ReplicationPad3DPrim_")
      .def(py::init<>())
      .def("__call__", &ReplicationPad3DPrimAdapter::Call, "Call ReplicationPad3D op.");
    m->def("pyboost_replication_pad_3d", &mindspore::pynative::Pyboost_ReplicationPad3D, "Encrypt the data.");
    (void)py::class_<ReshapePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReshapePrimAdapter>>(
      *m, "ReshapePrim_")
      .def(py::init<>())
      .def("__call__", &ReshapePrimAdapter::Call, "Call Reshape op.");
    m->def("pyboost_reshape", &mindspore::pynative::Pyboost_Reshape, "Encrypt the data.");
    (void)py::class_<ReverseV2PrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ReverseV2PrimAdapter>>(
      *m, "ReverseV2Prim_")
      .def(py::init<>())
      .def("__call__", &ReverseV2PrimAdapter::Call, "Call ReverseV2 op.");
    m->def("pyboost_reverse_v2", &mindspore::pynative::Pyboost_ReverseV2, "Encrypt the data.");
    (void)py::class_<RmsNormGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RmsNormGradPrimAdapter>>(
      *m, "RmsNormGradPrim_")
      .def(py::init<>())
      .def("__call__", &RmsNormGradPrimAdapter::Call, "Call RmsNormGrad op.");
    m->def("pyboost_rms_norm_grad", &mindspore::pynative::Pyboost_RmsNormGrad, "Encrypt the data.");
    (void)py::class_<RmsNormPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RmsNormPrimAdapter>>(
      *m, "RmsNormPrim_")
      .def(py::init<>())
      .def("__call__", &RmsNormPrimAdapter::Call, "Call RmsNorm op.");
    m->def("pyboost_rms_norm", &mindspore::pynative::Pyboost_RmsNorm, "Encrypt the data.");
    (void)py::class_<RsqrtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<RsqrtPrimAdapter>>(
      *m, "RsqrtPrim_")
      .def(py::init<>())
      .def("__call__", &RsqrtPrimAdapter::Call, "Call Rsqrt op.");
    m->def("pyboost_rsqrt", &mindspore::pynative::Pyboost_Rsqrt, "Encrypt the data.");
    (void)py::class_<ScatterAddExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ScatterAddExtPrimAdapter>>(
      *m, "ScatterAddExtPrim_")
      .def(py::init<>())
      .def("__call__", &ScatterAddExtPrimAdapter::Call, "Call ScatterAddExt op.");
    m->def("pyboost_scatter_add_ext", &mindspore::pynative::Pyboost_ScatterAddExt, "Encrypt the data.");
    (void)py::class_<ScatterPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ScatterPrimAdapter>>(
      *m, "ScatterPrim_")
      .def(py::init<>())
      .def("__call__", &ScatterPrimAdapter::Call, "Call Scatter op.");
    m->def("pyboost_scatter", &mindspore::pynative::Pyboost_Scatter, "Encrypt the data.");
    (void)py::class_<SearchSortedPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SearchSortedPrimAdapter>>(
      *m, "SearchSortedPrim_")
      .def(py::init<>())
      .def("__call__", &SearchSortedPrimAdapter::Call, "Call SearchSorted op.");
    m->def("pyboost_searchsorted", &mindspore::pynative::Pyboost_SearchSorted, "Encrypt the data.");
    (void)py::class_<SelectPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SelectPrimAdapter>>(
      *m, "SelectPrim_")
      .def(py::init<>())
      .def("__call__", &SelectPrimAdapter::Call, "Call Select op.");
    m->def("pyboost_select", &mindspore::pynative::Pyboost_Select, "Encrypt the data.");
    (void)py::class_<SigmoidGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SigmoidGradPrimAdapter>>(
      *m, "SigmoidGradPrim_")
      .def(py::init<>())
      .def("__call__", &SigmoidGradPrimAdapter::Call, "Call SigmoidGrad op.");
    m->def("pyboost_sigmoid_grad", &mindspore::pynative::Pyboost_SigmoidGrad, "Encrypt the data.");
    (void)py::class_<SigmoidPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SigmoidPrimAdapter>>(
      *m, "SigmoidPrim_")
      .def(py::init<>())
      .def("__call__", &SigmoidPrimAdapter::Call, "Call Sigmoid op.");
    m->def("pyboost_sigmoid", &mindspore::pynative::Pyboost_Sigmoid, "Encrypt the data.");
    (void)py::class_<SignPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SignPrimAdapter>>(
      *m, "SignPrim_")
      .def(py::init<>())
      .def("__call__", &SignPrimAdapter::Call, "Call Sign op.");
    m->def("pyboost_sign", &mindspore::pynative::Pyboost_Sign, "Encrypt the data.");
    (void)py::class_<SiLUGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SiLUGradPrimAdapter>>(
      *m, "SiLUGradPrim_")
      .def(py::init<>())
      .def("__call__", &SiLUGradPrimAdapter::Call, "Call SiLUGrad op.");
    m->def("pyboost_silu_grad", &mindspore::pynative::Pyboost_SiLUGrad, "Encrypt the data.");
    (void)py::class_<SiLUPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SiLUPrimAdapter>>(
      *m, "SiLUPrim_")
      .def(py::init<>())
      .def("__call__", &SiLUPrimAdapter::Call, "Call SiLU op.");
    m->def("pyboost_silu", &mindspore::pynative::Pyboost_SiLU, "Encrypt the data.");
    (void)py::class_<SinPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SinPrimAdapter>>(
      *m, "SinPrim_")
      .def(py::init<>())
      .def("__call__", &SinPrimAdapter::Call, "Call Sin op.");
    m->def("pyboost_sin", &mindspore::pynative::Pyboost_Sin, "Encrypt the data.");
    (void)py::class_<SliceExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SliceExtPrimAdapter>>(
      *m, "SliceExtPrim_")
      .def(py::init<>())
      .def("__call__", &SliceExtPrimAdapter::Call, "Call SliceExt op.");
    m->def("pyboost_slice_ext", &mindspore::pynative::Pyboost_SliceExt, "Encrypt the data.");
    (void)py::class_<SoftmaxBackwardPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SoftmaxBackwardPrimAdapter>>(
      *m, "SoftmaxBackwardPrim_")
      .def(py::init<>())
      .def("__call__", &SoftmaxBackwardPrimAdapter::Call, "Call SoftmaxBackward op.");
    m->def("pyboost_softmax_backward", &mindspore::pynative::Pyboost_SoftmaxBackward, "Encrypt the data.");
    (void)py::class_<SoftmaxPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SoftmaxPrimAdapter>>(
      *m, "SoftmaxPrim_")
      .def(py::init<>())
      .def("__call__", &SoftmaxPrimAdapter::Call, "Call Softmax op.");
    m->def("pyboost_softmax", &mindspore::pynative::Pyboost_Softmax, "Encrypt the data.");
    (void)py::class_<SoftplusExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SoftplusExtPrimAdapter>>(
      *m, "SoftplusExtPrim_")
      .def(py::init<>())
      .def("__call__", &SoftplusExtPrimAdapter::Call, "Call SoftplusExt op.");
    m->def("pyboost_softplus_ext", &mindspore::pynative::Pyboost_SoftplusExt, "Encrypt the data.");
    (void)py::class_<SoftplusGradExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SoftplusGradExtPrimAdapter>>(
      *m, "SoftplusGradExtPrim_")
      .def(py::init<>())
      .def("__call__", &SoftplusGradExtPrimAdapter::Call, "Call SoftplusGradExt op.");
    m->def("pyboost_softplus_grad_ext", &mindspore::pynative::Pyboost_SoftplusGradExt, "Encrypt the data.");
    (void)py::class_<SortExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SortExtPrimAdapter>>(
      *m, "SortExtPrim_")
      .def(py::init<>())
      .def("__call__", &SortExtPrimAdapter::Call, "Call SortExt op.");
    m->def("pyboost_sort_ext", &mindspore::pynative::Pyboost_SortExt, "Encrypt the data.");
    (void)py::class_<SplitTensorPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SplitTensorPrimAdapter>>(
      *m, "SplitTensorPrim_")
      .def(py::init<>())
      .def("__call__", &SplitTensorPrimAdapter::Call, "Call SplitTensor op.");
    m->def("pyboost_split_tensor", &mindspore::pynative::Pyboost_SplitTensor, "Encrypt the data.");
    (void)py::class_<SplitWithSizePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SplitWithSizePrimAdapter>>(
      *m, "SplitWithSizePrim_")
      .def(py::init<>())
      .def("__call__", &SplitWithSizePrimAdapter::Call, "Call SplitWithSize op.");
    m->def("pyboost_split_with_size", &mindspore::pynative::Pyboost_SplitWithSize, "Encrypt the data.");
    (void)py::class_<SqrtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SqrtPrimAdapter>>(
      *m, "SqrtPrim_")
      .def(py::init<>())
      .def("__call__", &SqrtPrimAdapter::Call, "Call Sqrt op.");
    m->def("pyboost_sqrt", &mindspore::pynative::Pyboost_Sqrt, "Encrypt the data.");
    (void)py::class_<SquarePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SquarePrimAdapter>>(
      *m, "SquarePrim_")
      .def(py::init<>())
      .def("__call__", &SquarePrimAdapter::Call, "Call Square op.");
    m->def("pyboost_square", &mindspore::pynative::Pyboost_Square, "Encrypt the data.");
    (void)py::class_<StackExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<StackExtPrimAdapter>>(
      *m, "StackExtPrim_")
      .def(py::init<>())
      .def("__call__", &StackExtPrimAdapter::Call, "Call StackExt op.");
    m->def("pyboost_stack_ext", &mindspore::pynative::Pyboost_StackExt, "Encrypt the data.");
    (void)py::class_<SubExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SubExtPrimAdapter>>(
      *m, "SubExtPrim_")
      .def(py::init<>())
      .def("__call__", &SubExtPrimAdapter::Call, "Call SubExt op.");
    m->def("pyboost_sub_ext", &mindspore::pynative::Pyboost_SubExt, "Encrypt the data.");
    (void)py::class_<SubPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SubPrimAdapter>>(
      *m, "SubPrim_")
      .def(py::init<>())
      .def("__call__", &SubPrimAdapter::Call, "Call Sub op.");
    m->def("pyboost_sub", &mindspore::pynative::Pyboost_Sub, "Encrypt the data.");
    (void)py::class_<SumExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<SumExtPrimAdapter>>(
      *m, "SumExtPrim_")
      .def(py::init<>())
      .def("__call__", &SumExtPrimAdapter::Call, "Call SumExt op.");
    m->def("pyboost_sum_ext", &mindspore::pynative::Pyboost_SumExt, "Encrypt the data.");
    (void)py::class_<TanhGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<TanhGradPrimAdapter>>(
      *m, "TanhGradPrim_")
      .def(py::init<>())
      .def("__call__", &TanhGradPrimAdapter::Call, "Call TanhGrad op.");
    m->def("pyboost_tanh_grad", &mindspore::pynative::Pyboost_TanhGrad, "Encrypt the data.");
    (void)py::class_<TanhPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<TanhPrimAdapter>>(
      *m, "TanhPrim_")
      .def(py::init<>())
      .def("__call__", &TanhPrimAdapter::Call, "Call Tanh op.");
    m->def("pyboost_tanh", &mindspore::pynative::Pyboost_Tanh, "Encrypt the data.");
    (void)py::class_<TilePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<TilePrimAdapter>>(
      *m, "TilePrim_")
      .def(py::init<>())
      .def("__call__", &TilePrimAdapter::Call, "Call Tile op.");
    m->def("pyboost_tile", &mindspore::pynative::Pyboost_Tile, "Encrypt the data.");
    (void)py::class_<TopkExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<TopkExtPrimAdapter>>(
      *m, "TopkExtPrim_")
      .def(py::init<>())
      .def("__call__", &TopkExtPrimAdapter::Call, "Call TopkExt op.");
    m->def("pyboost_topk_ext", &mindspore::pynative::Pyboost_TopkExt, "Encrypt the data.");
    (void)py::class_<TransposePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<TransposePrimAdapter>>(
      *m, "TransposePrim_")
      .def(py::init<>())
      .def("__call__", &TransposePrimAdapter::Call, "Call Transpose op.");
    m->def("pyboost_transpose", &mindspore::pynative::Pyboost_Transpose, "Encrypt the data.");
    (void)py::class_<TriuPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<TriuPrimAdapter>>(
      *m, "TriuPrim_")
      .def(py::init<>())
      .def("__call__", &TriuPrimAdapter::Call, "Call Triu op.");
    m->def("pyboost_triu", &mindspore::pynative::Pyboost_Triu, "Encrypt the data.");
    (void)py::class_<UniformExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UniformExtPrimAdapter>>(
      *m, "UniformExtPrim_")
      .def(py::init<>())
      .def("__call__", &UniformExtPrimAdapter::Call, "Call UniformExt op.");
    m->def("pyboost_uniform_ext", &mindspore::pynative::Pyboost_UniformExt, "Encrypt the data.");
    (void)py::class_<Unique2PrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<Unique2PrimAdapter>>(
      *m, "Unique2Prim_")
      .def(py::init<>())
      .def("__call__", &Unique2PrimAdapter::Call, "Call Unique2 op.");
    m->def("pyboost_unique2", &mindspore::pynative::Pyboost_Unique2, "Encrypt the data.");
    (void)py::class_<UniqueDimPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UniqueDimPrimAdapter>>(
      *m, "UniqueDimPrim_")
      .def(py::init<>())
      .def("__call__", &UniqueDimPrimAdapter::Call, "Call UniqueDim op.");
    m->def("pyboost_unique_dim", &mindspore::pynative::Pyboost_UniqueDim, "Encrypt the data.");
    (void)py::class_<UnstackExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UnstackExtPrimAdapter>>(
      *m, "UnstackExtPrim_")
      .def(py::init<>())
      .def("__call__", &UnstackExtPrimAdapter::Call, "Call UnstackExt op.");
    m->def("pyboost_unstack_ext", &mindspore::pynative::Pyboost_UnstackExt, "Encrypt the data.");
    (void)py::class_<UpsampleBilinear2DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleBilinear2DGradPrimAdapter>>(
      *m, "UpsampleBilinear2DGradPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleBilinear2DGradPrimAdapter::Call, "Call UpsampleBilinear2DGrad op.");
    m->def("pyboost_upsample_bilinear2d_grad", &mindspore::pynative::Pyboost_UpsampleBilinear2DGrad, "Encrypt the data.");
    (void)py::class_<UpsampleBilinear2DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleBilinear2DPrimAdapter>>(
      *m, "UpsampleBilinear2DPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleBilinear2DPrimAdapter::Call, "Call UpsampleBilinear2D op.");
    m->def("pyboost_upsample_bilinear2d", &mindspore::pynative::Pyboost_UpsampleBilinear2D, "Encrypt the data.");
    (void)py::class_<UpsampleLinear1DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleLinear1DGradPrimAdapter>>(
      *m, "UpsampleLinear1DGradPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleLinear1DGradPrimAdapter::Call, "Call UpsampleLinear1DGrad op.");
    m->def("pyboost_upsample_linear1d_grad", &mindspore::pynative::Pyboost_UpsampleLinear1DGrad, "Encrypt the data.");
    (void)py::class_<UpsampleLinear1DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleLinear1DPrimAdapter>>(
      *m, "UpsampleLinear1DPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleLinear1DPrimAdapter::Call, "Call UpsampleLinear1D op.");
    m->def("pyboost_upsample_linear1d", &mindspore::pynative::Pyboost_UpsampleLinear1D, "Encrypt the data.");
    (void)py::class_<UpsampleNearest1DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleNearest1DGradPrimAdapter>>(
      *m, "UpsampleNearest1DGradPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleNearest1DGradPrimAdapter::Call, "Call UpsampleNearest1DGrad op.");
    m->def("pyboost_upsample_nearest1d_grad", &mindspore::pynative::Pyboost_UpsampleNearest1DGrad, "Encrypt the data.");
    (void)py::class_<UpsampleNearest1DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleNearest1DPrimAdapter>>(
      *m, "UpsampleNearest1DPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleNearest1DPrimAdapter::Call, "Call UpsampleNearest1D op.");
    m->def("pyboost_upsample_nearest1d", &mindspore::pynative::Pyboost_UpsampleNearest1D, "Encrypt the data.");
    (void)py::class_<UpsampleNearest2DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleNearest2DGradPrimAdapter>>(
      *m, "UpsampleNearest2DGradPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleNearest2DGradPrimAdapter::Call, "Call UpsampleNearest2DGrad op.");
    m->def("pyboost_upsample_nearest2d_grad", &mindspore::pynative::Pyboost_UpsampleNearest2DGrad, "Encrypt the data.");
    (void)py::class_<UpsampleNearest2DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleNearest2DPrimAdapter>>(
      *m, "UpsampleNearest2DPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleNearest2DPrimAdapter::Call, "Call UpsampleNearest2D op.");
    m->def("pyboost_upsample_nearest2d", &mindspore::pynative::Pyboost_UpsampleNearest2D, "Encrypt the data.");
    (void)py::class_<UpsampleNearest3DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleNearest3DGradPrimAdapter>>(
      *m, "UpsampleNearest3DGradPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleNearest3DGradPrimAdapter::Call, "Call UpsampleNearest3DGrad op.");
    m->def("pyboost_upsample_nearest3d_grad", &mindspore::pynative::Pyboost_UpsampleNearest3DGrad, "Encrypt the data.");
    (void)py::class_<UpsampleNearest3DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleNearest3DPrimAdapter>>(
      *m, "UpsampleNearest3DPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleNearest3DPrimAdapter::Call, "Call UpsampleNearest3D op.");
    m->def("pyboost_upsample_nearest3d", &mindspore::pynative::Pyboost_UpsampleNearest3D, "Encrypt the data.");
    (void)py::class_<UpsampleTrilinear3DGradPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleTrilinear3DGradPrimAdapter>>(
      *m, "UpsampleTrilinear3DGradPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleTrilinear3DGradPrimAdapter::Call, "Call UpsampleTrilinear3DGrad op.");
    m->def("pyboost_upsample_trilinear3d_grad", &mindspore::pynative::Pyboost_UpsampleTrilinear3DGrad, "Encrypt the data.");
    (void)py::class_<UpsampleTrilinear3DPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<UpsampleTrilinear3DPrimAdapter>>(
      *m, "UpsampleTrilinear3DPrim_")
      .def(py::init<>())
      .def("__call__", &UpsampleTrilinear3DPrimAdapter::Call, "Call UpsampleTrilinear3D op.");
    m->def("pyboost_upsample_trilinear3d", &mindspore::pynative::Pyboost_UpsampleTrilinear3D, "Encrypt the data.");
    (void)py::class_<ViewPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ViewPrimAdapter>>(
      *m, "ViewPrim_")
      .def(py::init<>())
      .def("__call__", &ViewPrimAdapter::Call, "Call View op.");
    m->def("pyboost_view", &mindspore::pynative::Pyboost_View, "Encrypt the data.");
    (void)py::class_<ZerosLikeExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ZerosLikeExtPrimAdapter>>(
      *m, "ZerosLikeExtPrim_")
      .def(py::init<>())
      .def("__call__", &ZerosLikeExtPrimAdapter::Call, "Call ZerosLikeExt op.");
    m->def("pyboost_zeros_like_ext", &mindspore::pynative::Pyboost_ZerosLikeExt, "Encrypt the data.");
    (void)py::class_<ZerosPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<ZerosPrimAdapter>>(
      *m, "ZerosPrim_")
      .def(py::init<>())
      .def("__call__", &ZerosPrimAdapter::Call, "Call Zeros op.");
    m->def("pyboost_zeros", &mindspore::pynative::Pyboost_Zeros, "Encrypt the data.");
    (void)py::class_<DynamicQuantExtPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<DynamicQuantExtPrimAdapter>>(
      *m, "DynamicQuantExtPrim_")
      .def(py::init<>())
      .def("__call__", &DynamicQuantExtPrimAdapter::Call, "Call DynamicQuantExt op.");
    m->def("pyboost_dynamic_quant_ext", &mindspore::pynative::Pyboost_DynamicQuantExt, "Encrypt the data.");
    (void)py::class_<FusedInferAttentionScorePrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<FusedInferAttentionScorePrimAdapter>>(
      *m, "FusedInferAttentionScorePrim_")
      .def(py::init<>())
      .def("__call__", &FusedInferAttentionScorePrimAdapter::Call, "Call FusedInferAttentionScore op.");
    m->def("pyboost_fused_infer_attention_score", &mindspore::pynative::Pyboost_FusedInferAttentionScore, "Encrypt the data.");
    (void)py::class_<GroupedMatmulPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<GroupedMatmulPrimAdapter>>(
      *m, "GroupedMatmulPrim_")
      .def(py::init<>())
      .def("__call__", &GroupedMatmulPrimAdapter::Call, "Call GroupedMatmul op.");
    m->def("pyboost_grouped_matmul", &mindspore::pynative::Pyboost_GroupedMatmul, "Encrypt the data.");
    (void)py::class_<MoeFinalizeRoutingPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<MoeFinalizeRoutingPrimAdapter>>(
      *m, "MoeFinalizeRoutingPrim_")
      .def(py::init<>())
      .def("__call__", &MoeFinalizeRoutingPrimAdapter::Call, "Call MoeFinalizeRouting op.");
    m->def("pyboost_moe_finalize_routing", &mindspore::pynative::Pyboost_MoeFinalizeRouting, "Encrypt the data.");
    (void)py::class_<QuantBatchMatmulPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<QuantBatchMatmulPrimAdapter>>(
      *m, "QuantBatchMatmulPrim_")
      .def(py::init<>())
      .def("__call__", &QuantBatchMatmulPrimAdapter::Call, "Call QuantBatchMatmul op.");
    m->def("pyboost_quant_batch_matmul", &mindspore::pynative::Pyboost_QuantBatchMatmul, "Encrypt the data.");
    (void)py::class_<QuantV2PrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<QuantV2PrimAdapter>>(
      *m, "QuantV2Prim_")
      .def(py::init<>())
      .def("__call__", &QuantV2PrimAdapter::Call, "Call QuantV2 op.");
    m->def("pyboost_quant_v2", &mindspore::pynative::Pyboost_QuantV2, "Encrypt the data.");
    (void)py::class_<WeightQuantBatchMatmulPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<WeightQuantBatchMatmulPrimAdapter>>(
      *m, "WeightQuantBatchMatmulPrim_")
      .def(py::init<>())
      .def("__call__", &WeightQuantBatchMatmulPrimAdapter::Call, "Call WeightQuantBatchMatmul op.");
    m->def("pyboost_weight_quant_batch_matmul", &mindspore::pynative::Pyboost_WeightQuantBatchMatmul, "Encrypt the data.");
}
}// namespace mindspore::pynative
