if (internal_op_set.count(op_name()) != 0) {
    auto op = get_op();
    InferOutput(${internal_call_args});
    ${value_tuple_convert}
    ${create_input_address}
    PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
    uint64_t start_time = 0;
    PROFILER_START(start_time);
    InternalAscendCall(op, ${internal_call_args});
    PROFILER_END(start_time, runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask, "Internal" + op_name(), false);
    return ${return_values};
}
