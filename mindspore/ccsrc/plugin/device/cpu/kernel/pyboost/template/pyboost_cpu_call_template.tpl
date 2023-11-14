  MS_LOG(DEBUG) << op_name() << " call start";

  InferOutput(${call_args});

  const auto &cpu_kernel = kernel::Factory<kernel::NativeCpuKernelMod>::Instance().Create(op_name());
  if (cpu_kernel == nullptr) {
    MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Kernel build failed:#dmsg#Build cpu operator[" << op_name() << "] failed";
  }

  auto thread_pool = kernel::GetActorMgrInnerThreadPool();
  cpu_kernel->SetThreadPool(thread_pool);

  // ValueTuple to std::vector
  ${value_tuple_convert}
  // Convert ValuePtr to c++ scalar
  ${const_number_convert}
  // Async
  auto op = get_op();
  DispatchRun(
    std::make_shared<pynative::PyBoostDeviceTask>(
      [op, cpu_kernel, ${aclnn_call_args}]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        // Malloc for input tensors
        ${malloc_inputs}
        ${inplace_process}
        // Get input and output kernel tensors
        std::vector<KernelTensor *> input_kernel_tensors = GetInputKernelTensors(${aclnn_call_args});
        std::vector<KernelTensor *> output_kernel_tensors = GetOutputKernelTensors();
        auto ret = cpu_kernel->Init(primitive(), input_kernel_tensors, output_kernel_tensors);
        if (!ret) {
         MS_LOG(EXCEPTION) << trace::DumpSourceLines(node);
        }
        if (cpu_kernel->Resize(input_kernel_tensors, output_kernel_tensors) == kernel::KRET_RESIZE_FAILED) {
            MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Kernel build failed:#dmsg#CPU kernel op [" << op_name() << "] resize failed.";
        }

        // Malloc for output tensors
        PrepareOpOutputs(device_context, outputs, op->device_sync_promises());
        // cubeMathType: 0 - KEEP_DTYPE, 1 - ALLOW_FP32_DOWN_PRECISION
        ${get_cube_math_type}
        // Get workspace kernel tensors
        auto workspace_kernel_tensors = GetWorkspaceKernelTensors(cpu_kernel, device_context, op->op_name());
        // Do kernel launch
        auto ret = cpu_kernel->Launch(input_kernel_tensors, workspace_kernel_tensors, output_kernel_tensors, nullptr);
        MS_LOG(DEBUG) << "Launch end";
      }
    )
  );
  MS_LOG(DEBUG) << op_name() << " call end";
  return ${return_values};
