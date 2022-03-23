base=`git rev-parse --show-toplevel`
version=1.7.0

case $1 in
"arm64")
  cp ${base}/output/mindspore-lite-${version}-android-aarch64.tar.gz \
  ${base}/trc/system_test/release/android_aarch64/npu
  pushd ${base}/trc/system_test/release/android_aarch64/npu
  tar -xzf mindspore-lite-${version}-android-aarch64.tar.gz
  popd
;;
"arm32")
  cp ${base}/output/mindspore-lite-${version}-android-aarch32.tar.gz \
  ${base}/trc/system_test/release/android_aarch32/npu
  pushd ${base}/trc/system_test/release/android_aarch32/npu
  tar -xzf mindspore-lite-${version}-android-aarch32.tar.gz
  popd
  ;;
"x86")
  cp ${base}/output/mindspore-lite-${version}-linux-x64.tar.gz \
  ${base}/trc/system_test/release/ubuntu_x86
  pushd ${base}/trc/system_test/release/ubuntu_x86
  tar -xzf mindspore-lite-${version}-linux-x64.tar.gz
  popd
;;
esac