if (IsEnableInternalKernel() && internal_op_set.count(op_name()) != 0) {
    auto op = get_op();
    InferOutput(${internal_call_args});
    ${value_tuple_convert}
    ${const_number_convert}
    ${create_input_address}
    ${create_output_address}
    uint64_t start_time = 0;
    PROFILER_START(start_time);
    internal_${operator_name}(op, ${internal_real_call_args});
    PROFILER_END(start_time, runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask, "Internal" + op_name(), false);
    Mark("ExitFunc");
    return ${return_values};
}
