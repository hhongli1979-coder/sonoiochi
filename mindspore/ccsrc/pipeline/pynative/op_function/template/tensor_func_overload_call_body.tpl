py::object Tensor${class_name}(const py::args &py_args, const py::kwargs &py_kwargs) {
  MS_LOG(INFO) << "Call Tensor${class_name}";
  ${func_signatures}
  py::list args_list;
  py::list args(py_args);
  auto sig = parser.parse(py_args, py_kwargs, args_list);
  ${dispatch_body}
  MS_LOG(EXCEPTION) << "Failed to invoke the method. Check the input parameters.";
}

