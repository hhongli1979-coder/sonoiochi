
base=`git rev-parse --show-toplevel`
system_test=${base}/trc/system_test
app=${base}/trc/activation_sparsity/bin/net_runner

run_benchmark() {
 ${app} $1 $2 $3
}

run_benchmark ${system_test}/models_train/mobilenetv2_fwd.mindir.ms \
${system_test}/train_io/mobilenetv2_input1.bin \
${system_test}/train_io/mobilenetv2_output_notrain.bin

run_benchmark ${base}/trc/expression/mobile_export.ms \
${system_test}/train_io/mobilenetv2_input1.bin \
${system_test}/train_io/mobilenetv2_output_notrain.bin