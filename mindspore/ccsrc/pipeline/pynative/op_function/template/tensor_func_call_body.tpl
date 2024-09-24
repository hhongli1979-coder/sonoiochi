py::object Tensor${class_name}(const py::args &py_args, const py::kwargs &py_kwargs) {
  MS_LOG(INFO) << "Call Tensor${class_name}";
  ${func_signatures}
  py::list args;
  parser.parse(py_args, py_kwargs, args);
  return ToPython(Tensor${class_name}Register::GetOp()(args));
}

