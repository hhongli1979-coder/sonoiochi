void internal_${operator_name}(const std::shared_ptr<pyboost::OpRunner> &op, ${call_args_with_type}) {
  if (!is_plugin_loaded) {
    LoadPlugin();
  }
  static std::shared_ptr<${op_name}KernelInfoAdapter> kernel_info_adapter = nullptr;
  if (kernel_info_adapter == nullptr) {
    kernel_info_adapter = Factory<${op_name}KernelInfoAdapter>::Instance().Create("${op_name}");
  }
  kernel_info_adapter->InternalKernelCall(op, ${call_args_after_convert});
}
