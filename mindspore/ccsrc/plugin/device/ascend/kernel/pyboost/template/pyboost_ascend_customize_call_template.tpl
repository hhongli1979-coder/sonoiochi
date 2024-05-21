  PyBoostUtils::DumpOperatorDatas(op_name() + " operator inputs: \n", ${call_args});
  ${customize_func}(get_op(), ${call_args});
  PyBoostUtils::DumpOperatorDatas(op_name() + " operator outputs: \n", outputs_);
  return ${return_values};