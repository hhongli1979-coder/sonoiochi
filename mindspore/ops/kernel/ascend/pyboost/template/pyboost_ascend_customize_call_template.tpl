  ProfileMemoryInfo();
  ${check_expression}
  ${customize_func}(get_op(), ${call_args});
  get_op()->CreateOutputSimpleInfo();
  return ${return_values};