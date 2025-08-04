py::object ${func_name}_OP(const PrimitivePtr &prim, const std::vector<ops::OP_DTYPE>& source_type, ${input_args}) {
    MS_LOG(DEBUG) << "Run ${func_name} start";
    auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);
    std::string target;
    const auto &group_str = GetValue<std::string>(group);
    bool is_lccl = false;
    if (group_str.compare(0, 4, "mccl") == 0) {
        target = "CPU";
    } else if (group_str.compare(0,4,"lccl") == 0) {
        is_lccl = true;
    } else {
        target = op_run_info->device_target;
    }
    const auto type = GetPredictOutTypeByName(prim->name());
    static auto top_type = GetPredictOutTypeByOutputNum(op_run_info->op_prim, type);

    auto py_output = tensor::MakeTuple<tensor::TensorWrapper, ${output_num}>();
    auto promises = tensor::TransformPromise(py_output);

    py::object comm_handle_py_obj = py::none();
    kernel::pyboost::CommHandlePtr comm_handle{nullptr};
    MS_LOG(WARNING) << "liuzihan debug is lccl " << is_lccl;

    if (!is_lccl) {
        auto comm_handle_py = std::make_shared<hal::CommHandlePy>(runtime::OpRunner::GetDeviceContext(target));
        comm_handle_py_obj = py::cast(comm_handle_py);

        comm_handle_py->comm_handle()->CreateEvent();
        comm_handle = comm_handle_py->comm_handle();
    }

    {
        GilReleaseWithCheck release_gil;
        op_run_info->source_type = source_type;
        DispatchOp(
            std::make_shared<PyboostPromiseTask>(
            [${op_args}, comm_handle, target, promises](const PyboostOpRunInfoPtr &op_run_info) {
                MS_LOG(DEBUG) << "Run frontend task ${func_name} start";
                auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
                kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->stream_id);

               // stub tensor to tensor.
               ${convert_stub}
               ${implicit_cast}

                kernel::pyboost::OpRunStatus::Get().set_run_info(
                            kernel::pyboost::OpStatus(op_run_info->async_status.disable_mix_precision,
                                                      op_run_info->async_status.is_jit_compiling,
                                                      op_run_info->async_status.custom_bprop_cell_count,
                                                      op_run_info->device_target));
                kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);
                // Run op
                auto outputs = kernel::pyboost::${operator_name}_inner(${cast_args}, comm_handle, target);
                auto op = kernel::pyboost::OpRunStatus::Get().GetLastOp();
                // Data sync in mix mode(Graph and PyNative)
                PyNativeAlgo::PyBoost::DataSyncForGraph(op);
                kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);
                tensor::SetPromise(promises, outputs);
                MS_LOG(DEBUG) << "Run frontend task ${func_name} end";
            },
            [promises]() {
              tensor::SetException(promises);
            }, op_run_info)
        );
        MS_LOG(DEBUG) << "Run ${func_name} end";
    }
    return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output, is_lccl ? nullptr : comm_handle_py_obj.release().ptr()));
}
