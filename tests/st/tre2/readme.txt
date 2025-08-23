$ git diff mindspore/ops/kernel/gpu/nn/convolution/conv2d_cudnn_gpu_kernel.h
diff --git a/mindspore/ops/kernel/gpu/nn/convolution/conv2d_cudnn_gpu_kernel.h b/mindspore/ops/kernel/gpu/nn/convolution/conv2d_cudnn_gpu_kernel.h
index 7fc242541f8..87130ab8a2f 100644
--- a/mindspore/ops/kernel/gpu/nn/convolution/conv2d_cudnn_gpu_kernel.h
+++ b/mindspore/ops/kernel/gpu/nn/convolution/conv2d_cudnn_gpu_kernel.h
@@ -28,6 +28,7 @@
 #include "kernel/gpu/cuda_impl/cuda_ops/convolution/convolution_ops_impl.cuh"
 #include "kernel/gpu/cuda_impl/cuda_ops/pad_impl.cuh"
 #include "distributed/embedding_cache/cache_strategy/lru_cache.h"
+#include "utils/ms_utils.h"
 
 using mindspore::distributed::LRUCache;
 namespace mindspore {
@@ -395,6 +396,10 @@ class ConvolutionCudnnGpuKernel : public AbstractConvolutionGpuKernel {
     if (!filter_grad_shape_to_algo_cache_ptr_->Get(input_shape, &filter_grad_algo_)) {
       filter_grad_algo_ = SelectBackwardFilterAlgorithm(cudnn_handle_, cudnn_data_type_, real_desc, tensor0_desc_,
                                                         conv_desc_, filter_desc_, conv_args->group);
+      auto bwd_filter_algo = common::GetEnv("CONV_BWD_FILTER_ALGO");
+      if (!bwd_filter_algo.empty()) {
+        filter_grad_algo_ = static_cast<cudnnConvolutionBwdFilterAlgo_t>(std::stoi(bwd_filter_algo));
+      }
       if (filter_grad_shape_to_algo_cache_ptr_->IsFull()) {
         std::vector<LRUCache<std::vector<int64_t>, cudnnConvolutionBwdFilterAlgo_t, VectorLongHash>::Element> left;
         filter_grad_shape_to_algo_cache_ptr_->TryEvict(2, &left);
@@ -657,6 +662,7 @@ bool ConvolutionCudnnGpuKernel<T>::LaunchForward(const ConvolutionArgs &conv_arg
   if (conv_args.use_pad && workspace.size() >= kIndex2) {
     padded_addr = GetDeviceAddress<void>(workspace, kIndex1);
   }
+  MS_VLOG(50001) << "forward_algo_ = " << forward_algo_;
   if (conv_args.use_pad) {
     if (conv_args.data_format == kOpFormat_NHWC) {
       CalConv2dPadNHWC(conv_args, input_addr, padded_addr, stream_ptr);
@@ -690,6 +696,7 @@ bool ConvolutionCudnnGpuKernel<T>::LaunchInputGrad(const ConvolutionArgs &conv_a
   if (conv_args.use_pad && workspace.size() >= kIndex2) {
     padded_addr = GetDeviceAddress<void>(workspace, kIndex1);
   }
+  MS_VLOG(50001) << "input_grad_algo_ = " << input_grad_algo_;
   if (conv_args.use_pad) {
     CHECK_CUDNN_RET_WITH_EXCEPT_NOTRACE(
       cudnnConvolutionBackwardData(cudnn_handle_, &conv_args.alpha, filter_desc_, filter_addr, tensor0_desc_, dy_addr,
@@ -723,6 +730,7 @@ bool ConvolutionCudnnGpuKernel<T>::LaunchFilterGrad(const ConvolutionArgs &conv_
   if (conv_args.use_pad && workspace.size() >= kIndex2) {
     padded_addr = GetDeviceAddress<void>(workspace, kIndex1);
   }
+  MS_VLOG(50001) << "filter_grad_algo_ = " << filter_grad_algo_;
   if (conv_args.use_pad) {
     if (conv_args.data_format == kOpFormat_NHWC) {
       CalConv2dPadNHWC(conv_args, input_addr, padded_addr, stream_ptr);
