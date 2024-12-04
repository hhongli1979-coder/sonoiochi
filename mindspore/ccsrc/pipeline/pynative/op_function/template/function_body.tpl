${return_type} ${op_name}(${input_args_with_type}) {
  MS_LOG(DEBUG) << "In ${op_name} function";
  static bool no_bprop_expander =
    expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim::kPrim${class_name}->name()) == nullptr;
  SpliceGradGuard splice_grad_guard(no_bprop_expander);

  const auto &device_target = GetDeviceTarget();
  auto op = CREATE_PYBOOST_OP(${class_name}, device_target);
  auto output = op->Call(${input_args});
  if (NeedAutoGrad()) {
    static auto ${op_name}_grad_func = AutoGradFactory::Get().GetGradFunction<${class_name}GradFunc>(OpType::k${class_name});
    ${op_name}_grad_func(op, ${input_args});
  } else if (mindspore::pynative::PyNativeAlgo::Common::GetOpTypeFromOpdef(ops::${op_def_name}) == mindspore::pynative::OperatorType::kInplaceOp) {
    mindspore::pynative::PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]);
  }
  MS_LOG(DEBUG) << "Out ${op_name} function";
  OpGlobalStatus::Get().SetLastOp(op);
  return output;
}

