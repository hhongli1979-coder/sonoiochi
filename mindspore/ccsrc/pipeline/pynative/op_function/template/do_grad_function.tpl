void DoGrad${class_name}Inner(${grad_args_with_type}, const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGrad${class_name}";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::g${class_name});
  auto grad_info = std::make_shared<OpGradInfo>();
  grad_info->op_prim = prim::kPrim${class_name};
  grad_info->input_value = {${grad_input_args}};
  grad_info->operator_type = op_type;
  grad_info->out_value = output_value;
  PyNativeAlgo::AutoGradUtil::SetInfer${is_multi}OutputToGrad(grad_info, op);
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGrad${class_name}";
}

void DoGrad${class_name}(${grad_args_with_type}) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::${op_def_name}) == OperatorType::kInplaceOp;
  static bool has_derivative = ${has_derivative};

  auto output_value = PyNativeAlgo::AutoGradUtil::Make${is_multi}Output(
    kernel::pyboost::OpGlobalStatus::Get().RequireGrad(),
    op,
    kernel::pyboost::OpGlobalStatus::Get().RequireGrad()
      ? PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index()
      : 0${view_arg});
  if (has_derivative && NeedAutoGrad()) {
    DoGrad${class_name}Inner(op, ${grad_input_args_with_optional}, output_value);
  } else if (is_inplace_op) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]);
  }
}