namespace {
inline static ${return_type} ${op_name}_inner(${call_args_with_type}) {
  MS_LOG(DEBUG) << "View ${op_name} Call start";
  tensor::TensorPtrList outputs;
  auto storage_info_list = ops::${storage_calc}BasicTypeCalc(${call_args});
  if (MS_LIKELY(!storage_info_list.empty())) {
    // device info
    const auto &device_target = GetDeviceTarget();
    const auto &device_context = runtime::OpRunner::GetDeviceContext(device_target);
    auto cur_stream_id = CurrentStream::id();
    // Create device address for input tensors
    PyBoostUtils::PrepareOpInputs(device_context, cur_stream_id, ${call_tensors});
    PyBoostUtils::CreateOutputTensor(device_context, ${input}, storage_info_list${storage_info_idx}, &outputs);
    // Async
    PyBoostUtils::DispatchRun(
      std::make_shared<runtime::PyBoostDeviceTask>(
        [device_context, ${call_tensors}](){
          MS_LOG(DEBUG) << "View device task ${op_name} start";
          PyBoostUtils::MallocOpInputsForView(device_context, ${call_tensors});
          MS_LOG(DEBUG) << "View device task ${op_name} end";
        }
      )
    );
  } else {
    MS_LOG_EXCEPTION << "View unsupported:" << "${class_name}" <<" or input ERROR";
  }
  MS_LOG(DEBUG) << "View ${op_name} Call end";
  return ${return_values};
}
} //  namespace

${return_type} ${op_name}(${input_args_with_type}) {
  MS_LOG(DEBUG) << "In ${op_name} function";

  auto output = ${op_name}_inner(${input_args});

  static auto ${op_name}_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().${class_name}GradFuncObj;
  ${op_name}_grad_func(output, ${input_args});

  MS_LOG(DEBUG) << "Out ${op_name} function";
  return output;
}
