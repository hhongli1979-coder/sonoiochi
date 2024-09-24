py::object ${func_name}_Base(const PrimitivePtr &prim, const py::list &py_args, const py::dict &py_kwargs) {
  #ifndef ENABLE_TEST
    MS_LOG(DEBUG) << "Run ${func_name} start";
    static Converter converter(&ops::${op_def_name});
    ${func_signatures}
    py::list args; 
    auto sig = parser.parse(py_args, py_kwargs, args);
    auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
    op_run_info->signatures = ops::gPow.signatures_;
    converter.Parse(args);
    converter.SetPythonSignature(&sig);

    static auto top_type = PredictOutType(op_run_info);
    auto node = stub::MakeTopNode(top_type);
    GilReleaseWithCheck release_gil;
    op_run_info->stub_output = node.second;
    op_run_info->source_type = converter.source_type();
    ${dispatch_body}
    MS_LOG(DEBUG) << "Run ${func_name} end";
    return node.first;
  #else
    return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
  #endif
}

void ${func_name}_Test(const py::list &py_args, const py::dict &py_kwargs) {
  static Converter converter(&ops::${op_def_name});
  ${func_signatures}
  py::list args; 
  auto sig = parser.parse(py_args, py_kwargs, args);
  converter.Parse(args);
  converter.SetPythonSignature(&sig);
  ${dispatch_body}
}

py::object ${func_name}(const py::args &args, const py::kwargs &kwargs) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  return ${func_name}_Base(prim, args[1], kwargs);
}

class ${class_name}PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ${class_name}PrimAdapter() : PrimitiveFunctionAdapter() {}
   ~${class_name}PrimAdapter() = default;
   std::string name() override { return "${class_name}"; }
   py::object Call(const py::args &args, const py::kwargs &kwargs) {
     runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                        "${class_name}", false, true);
     return ${func_name}_Base(prim::kPrim${class_name}, args, kwargs);
   }
};
