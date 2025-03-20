if (IsEnableInternalKernel() && internal_op_set.count(op_name()) != 0) {
    auto op = get_op();
    InferOutput(${internal_call_args});
    ${value_tuple_convert}
    ${const_number_convert}
    ${create_input_address}
    ${create_output_address}
    internal_${operator_name}(op, ${internal_real_call_args});
    Mark("ExitFunc");
    return ${return_values};
}
