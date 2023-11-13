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
      [this, op, cpu_kernel, ${aclnn_call_args}]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        // Malloc for input tensors
        ${malloc_inputs}
        ${inplace_process}
        // Get input and output kernel tensors
        auto input_kernel_tensors = GetInputKernelTensors(input_tensor, other_tensor, alpha);
        auto output_kernel_tensors = GetOutputKernelTensors();
        std::vector<KernelTensor *> input_kernel_tensors_ptr;
        std::vector<KernelTensor *> output_kernel_tensors_ptr;
        std::transform(input_kernel_tensors.begin(),input_kernel_tensors.end(),
                      std::back_inserter(input_kernel_tensors_ptr), [] (const auto &item) {return item.get();})
        std::transform(output_kernel_tensors.begin(),output_kernel_tensors.end(),
                      std::back_inserter(output_kernel_tensors_ptr), [] (const auto &item) {return item.get();})
        auto ret = cpu_kernel->Init(primitive(), input_kernel_tensors_ptr, output_kernel_tensors_ptr);
        if (!ret) {
         MS_LOG(EXCEPTION) << "Init " << op_name() << " failed";
        }
        if (cpu_kernel->Resize(input_kernel_tensors_ptr, output_kernel_tensors_ptr) == kernel::KRET_RESIZE_FAILED) {
            MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Kernel build failed:#dmsg#CPU kernel op [" << op_name() << "] resize failed.";
        }

        // Malloc for output tensors
        PrepareOpOutputs(device_context, outputs, op->device_sync_promises());
        // cubeMathType: 0 - KEEP_DTYPE, 1 - ALLOW_FP32_DOWN_PRECISION
        ${get_cube_math_type}
        // Get workspace kernel tensors
        auto workspace_kernel_tensors = GetWorkspaceKernelTensors(cpu_kernel, device_context, op_name());

        // Do kernel launch
        if (!cpu_kernel->Launch(input_kernel_tensors_ptr, workspace_kernel_tensors, output_kernel_tensors_ptr, nullptr)) {
          MS_LOG(EXCEPTION) << "Launch kernel failed, name: " << op_name();
        }
        MS_LOG(DEBUG) << "Launch end";
      }
    )
  );
  MS_LOG(DEBUG) << op_name() << " call end";
  return ${return_values};
