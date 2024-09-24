py::object Tensor${class_name}(const py::args &args) {
  MS_LOG(INFO) << "Call Tensor${class_name}";
  static StubTensorConverter _convert_stub;
  return _convert_stub(Tensor${class_name}Register::GetOp()(args));
}

