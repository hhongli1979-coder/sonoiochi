py::object Tensor${class_name}(const py::args &py_args, const py::kwargs &py_kwargs) {
  MS_LOG(INFO) << "Call Tensor${class_name}";
  ${func_signatures}
  py::list args_list;
  py::list args(py_args);
  parser.parse(py_args, py_kwargs, args_list);
  return ToPython(Tensor${class_name}Register::GetOp()(args_list));
}

