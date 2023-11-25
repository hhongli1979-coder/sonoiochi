py::object ${func_name}(const py::args &args) {
  runtime::ProfilerStageRecorder recorder(runtime::ProfilerStage::kRunOp);
  auto op_run_info = PyNativeAlgo::PyBoost::Init(args);
  static Converter converter(&ops::${op_def_name});
  auto input_index = py::isinstance<PrimitivePyAdapter>(args[0])? kIndex1: kIndex0;
  py::list input_args = args[input_index];
  converter.Parse(input_args);
  ${parser_body}
  op_run_info->base_op_run_info.op_name = "${class_name}";
  op_run_info->op_grad_info->op_prim = std::make_shared<Primitive>(op_run_info->base_op_run_info.op_name);
  auto top_type = PredictOutType(op_run_info);
  auto node = stub::MakeTopNode(top_type);
  GilReleaseWithCheck release_gil;
  op_run_info->stub_output = node.second;

    DispatchOp(
      std::make_shared<FrontendTask>(
        [${op_args}](const FrontendOpRunInfoPtr &op_run_info) {
          // stub tensor to tensor.
          ${convert_stub}

          // Create op
          auto op = CREATE_PYBOOST_OP(${op_name}, op_run_info->base_op_run_info.device_target);
          op->set_primitive(op_run_info->op_grad_info->op_prim);

          // Do mixed precision and implicit cast
          auto [${cast_args}] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs(op_run_info, ${call_args});

          // Run op
          (void)op->Call(${cast_args});
          ${optional_to_value}
          // Update op and op_run_info by op outputs
          PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, {${grad_args}}, op_run_info);

          // Do auto grad
          if (op_run_info->requires_grad) {
            op->DoGrad();
          }

          MS_LOG(DEBUG) << "Dispatch ${func_name} end";
        },
        op_run_info
      )
    );
  return node.first;
}
