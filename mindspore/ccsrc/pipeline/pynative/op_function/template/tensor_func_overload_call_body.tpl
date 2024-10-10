py::object Tensor${class_name}(const py::args &py_args, const py::kwargs &py_kwargs) {
  static mindspore::pynative::PythonArgParser parser({
    ${signatures}
  });
  py::object *object_list[${max_args}];
  auto sig = parser.parse(py_args, py_kwargs, object_list);
  py::list arg_list;
  for (auto obj : object_list){
    arg_list.append(*obj);
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  std::string backend = ms_context->get_param < std::string > (MS_CTX_DEVICE_TARGET);

  switch (sig.index_) {
    ${dispatch_cases}
  }
}

