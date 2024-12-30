  ProfileTrackerTask();
  ${check_expression}
  ${customize_func}(get_op(), ${call_args});
  get_op()->CreateOutputSimpleInfoForView(${is_tuple_output});
  ProfileTrackerInput(${call_args});
  ProfileTrackerOutput(${return_values});
  return ${return_values};