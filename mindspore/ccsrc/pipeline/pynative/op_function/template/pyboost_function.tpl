${forward_return_types} ${func_name}_forward(${forward_args_with_type}) {
  // Create op
  auto op = CREATE_PYBOOST_OP(${op_name}, kernel::pyboost::OpGlobalStatus::Get().device_target());

  // Run op
  auto outputs = op->Call(${cast_args});
  ${cast_optional_to_value}

  // Do auto grad
  static auto op_type = PyNativeAlgo::Common::GetOpTypeFromOpdef(ops::${op_def_name});
  if (kernel::pyboost::OpGlobalStatus::Get().RequireGrad()) {
    auto grad_info = std::make_shared<OpGradInfo>();
    grad_info->op_prim = op->primitive();
    grad_info->output_value_simple_info = op->output_value_simple_info();
    MS_EXCEPTION_IF_NULL(grad_info->output_value_simple_info);
    grad_info->output_value_simple_info->is_tuple_output_ = false;
    grad_info->input_value = {${grad_args}};
    grad_info->out_value = PyNativeAlgo::AutoGradUtil::Make${is_multi}Output(
      kernel::pyboost::OpGlobalStatus::Get().RequireGrad(),
      op,
      kernel::pyboost::OpGlobalStatus::Get().RequireGrad()
        ? PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index()
        : 0${view_arg});
    PyNativeAlgo::AutoGradUtil::SetInfer${is_multi}OutputToGrad(grad_info, op);
    PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  } else if (op_type == OperatorType::kInplaceOp) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]);
  }

  return outputs;
}


py::object ME_EXPORT ${func_name}_Base(const PrimitivePtr &prim, const py::list &args) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run ${func_name} start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::${op_def_name}.signatures_;
    static Converter converter(&ops::${op_def_name});
    converter.Parse(args);
    ${parser_body}

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    static auto op_type = PyNativeAlgo::Common::GetOpTypeFromOpdef(ops::${op_def_name});
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    op_run_info->op_grad_info->operator_type = op_type;
    DispatchOp(
      std::make_shared<FrontendTask>(
        [${op_args}, prim](const FrontendOpRunInfoPtr &op_run_info) {
          MS_LOG(DEBUG) << "Run frontend task ${func_name} start";
          auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

          // stub tensor to tensor.
          ${convert_stub}

          // Do mixed precision and implicit cast
          static const std::vector<std::vector<size_t>> same_type_table{${same_type}};
          auto [${cast_args}] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<${type_num}>(op_run_info, same_type_table, ${call_args});

          kernel::pyboost::OpGlobalStatus::Get().set_run_info(
            kernel::pyboost::OpStatus(op_run_info->async_status.disable_mix_precision,
                                      op_run_info->async_status.is_jit_compiling,
                                      op_run_info->async_status.custom_bprop_cell_count,
                                      op_run_info->base_op_run_info.device_target));
          kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

          auto real_out = ${func_name}_forward(${cast_args});
          auto op = kernel::pyboost::OpGlobalStatus::Get().GetLastOp();

          // Set output value to python
          PyNativeAlgo::PyBoost::UpdateStubOutput(op, op_run_info->stub_output, op->output_abs(), real_out);
          // Data sync in mix mode(Graph and PyNative)
          PyNativeAlgo::PyBoost::DataSyncForGraph(op);
          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);


          kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

          MS_LOG(DEBUG) << "Run frontend task ${func_name} end";
        },
        op_run_info
      )
    );
    MS_LOG(DEBUG) << "Run ${func_name} end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

py::object ME_EXPORT ${func_name}(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return ${func_name}_Base(prim, args[1]);
}

class ME_EXPORT ${class_name}PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ${class_name}PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~${class_name}PrimAdapter() = default;
   std::string name() override { return "${class_name}"; }
   py::object Call(const py::list &args) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "${class_name}", false, true);
     return ${func_name}_Base(prim::kPrim${class_name}, args);
   }
};
