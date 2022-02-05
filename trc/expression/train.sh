base=`git rev-parse --show-toplevel`
#debug="gdb --args"
#model=${base}/trc/system_test/models_train/mobilenetv2_train.mindir.ms
model=${base}/trc/expression/mnv2_train.ms

LD_LIBRARY_PATH=${base}/mindspore/lite/build/minddata:${base}/mindspore/lite/test/do_test \
  ${debug} ${base}/trc/net_demo/net_runner \
  -f ${model} \
  -e 5000 \
  -d /opt/share/dataset/Cifar10 
