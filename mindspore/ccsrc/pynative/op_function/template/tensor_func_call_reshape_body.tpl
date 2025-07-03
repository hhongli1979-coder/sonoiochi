py::object TensorMethodReshape(const py::object &self, const py::args &py_args, const py::kwargs &py_kwargs) {
  static mindspore::pynative::PythonArgParser parser({"Reshape(tuple[int]|tensor|list[int] *shape)"}, "reshape");
  auto input_tensor = mindspore::pynative::UnpackTensor(self, "reshape");
  auto parse_args = parser.Parse(py_args, py_kwargs, true);
  parse_args.InsertInputTensor(0, self);
  #ifndef ENABLE_TEST
    MS_LOG(INFO) << "Call TensorReshape";
    auto res = mindspore::pynative::Pyboost_Reshape_OP(mindspore::prim::kPrimReshape, parse_args.src_types_, input_tensor,
                                                      parse_args.ToBasicIntVector(1));
    trace::Capture(parse_args.arg_list_, mindspore::prim::kPrimReshape, &res);
    return res;
  #else
    MS_LOG(INFO) << "Callback python method in UT: tensor_reshape";
    py::function fn = python_adapter::GetPyFn("mindspore.ops.tensor_method", "tensor_reshape");
    py::object res = fn(self, *py_args, **py_kwargs);
    return res;
#endif
}
