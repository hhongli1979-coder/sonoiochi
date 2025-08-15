${return_type} ${op_name}(${input_args_with_type}) {
  MS_LOG(DEBUG) << "In ${op_name} function";

  // ${op_name}_impl is customized, which inherently includes differentiation and
  // is implemented in mindspore/ccsrc/pyboost/functions/customize/view_impl.h
  auto output = ${op_name}_impl(${input_args});

  MS_LOG(DEBUG) << "Out ${op_name} function";
  return output;
}
