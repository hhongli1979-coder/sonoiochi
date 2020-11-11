base=`git rev-parse --show-toplevel`
pushd ${base}
rm -rf third_party/libjpeg-turbo
./build.sh -I arm64 -T on -j 30 || exit 1
rm -rf third_party/libjpeg-turbo
./build.sh -I arm32 -T on -j 30 || exit 1
rm -rf third_party/libjpeg-turbo
./build.sh -I x86_64 -T on -j 30 || exit 1
 cp output/mindspore-lite-1.0.0-runtime-arm64-cpu-train.tar.gz ${base}/trc/system_test/release/android_aarch64 || exit 1
 cp output/mindspore-lite-1.0.0-runtime-arm32-cpu-train.tar.gz ${base}/trc/system_test/release/android_aarch32 || exit 1
 cp output/mindspore-lite-1.0.0-runtime-x86-cpu-train.tar.gz ${base}/trc/system_test/release/ubuntu_x86 || exit 1
 cp output/mindspore-lite-1.0.0-converter-ubuntu.tar.gz  ${base}/trc/system_test/release/ubuntu_x86 || exit 1
 pushd ${base}/mindspore/lite/test
./run_net_train.sh -r ${base}/trc/system_test/release \
-m ${base}/trc/system_test/train_models \
 -i ${base}/trc/system_test/train_io \
 -d 66J0218B22000854 
 popd
 popd


