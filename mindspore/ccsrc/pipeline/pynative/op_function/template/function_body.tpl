${return_type} ${op_name}(${input_args_with_type}) {
  MS_LOG(DEBUG) << "In ${op_name} function";
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::${op_def_name}) == OperatorType::kInplaceOp;
  static bool has_derivative = ${has_derivative};

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(${class_name}, device_target);
  auto output = op->Call(${input_args});
  
  if (has_derivative && NeedAutoGrad()) {
    static auto ${op_name}_grad_func = AutoGradFactory::Get().GetGradFunction<${class_name}GradFunc>(OpType::k${class_name});
    ${op_name}_grad_func(op, ${input_args});
  } else if (is_inplace_op) {
    kernel::pyboost::BumpVersion::Get().bump_version()(op->outputs()[0]);
  }
  MS_LOG(DEBUG) << "Out ${op_name} function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

