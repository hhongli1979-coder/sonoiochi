
py::object PYNATIVE_EXPORT ${func_name}_OP(const PrimitivePtr &prim, const std::vector<ops::OP_DTYPE>& source_type, ${input_args}) {
  return view::${func_name}_Impl(prim, source_type, ${op_args});
}
