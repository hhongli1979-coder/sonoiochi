export ANDROID_NDK=/opt/tools/android-ndk-r21d
export HWHIAI_DDK=/opt/tools/hwhiai-ddk-100.500.010.010
export MSLITE_ENABLE_TOOLS=on
export MSLITE_ENABLE_TESTCASES=on
version=1.2.0
PATH=$PATH:/opt/tools/platform-tools
while getopts "net:vm:" opt; do
    case ${opt} in
        n)
	    no_compile=1
            ;;
        e)
        create_pb=1
        ;;
        t)
        epoch_num="-t ${OPTARG}"
        ;;
        v)
	    valgrind="-v "
            ;;
        ?)
            echo "unknown para"
            exit 1;;
    esac
done

base=`git rev-parse --show-toplevel`
export CLOUD_MODEL_ZOO=${base}/model_zoo/
pushd ${base}
if [[ "${no_compile}" != "1" ]]; then
  rm -rf third_party/libjpeg-turbo
<<<<<<< HEAD
  ./build.sh -I arm64  -T on -n full -j 30 -e cpu || exit 1
  mkdir -p ${base}/trc/system_test/release/android_aarch64 || exit 1
  cp output/mindspore-lite-${version}-train-android-aarch64.tar.gz ${base}/trc/system_test/release/android_aarch64 || exit 1
  rm -rf third_party/libjpeg-turbo
  ./build.sh -I arm32 -T on -n full -j 30 || exit 1
  mkdir -p ${base}/trc/system_test/release/android_aarch32 || exit 1
  cp output/mindspore-lite-${version}-train-android-aarch32.tar.gz ${base}/trc/system_test/release/android_aarch32 || exit 1
  rm -rf third_party/libjpeg-turbo
  ./build.sh -I x86_64 -T on -n full -j 30 || exit 1
=======
  ./build.sh -I arm64  -j 30 || exit 1
  mkdir -p ${base}/trc/system_test/release/android_aarch64 || exit 1
  cp output/mindspore-lite-${version}-android-aarch64.tar.gz ${base}/trc/system_test/release/android_aarch64 || exit 1
  rm -rf third_party/libjpeg-turbo
  ./build.sh -I arm32 -j 30 || exit 1
  mkdir -p ${base}/trc/system_test/release/android_aarch32 || exit 1
  cp output/mindspore-lite-${version}-android-aarch32.tar.gz ${base}/trc/system_test/release/android_aarch32 || exit 1
  rm -rf third_party/libjpeg-turbo
  ./build.sh -I x86_64 -j 30 || exit 1
>>>>>>> float16
  mkdir -p ${base}/trc/system_test/release/ubuntu_x86 || exit 1
  cp output/mindspore-lite-${version}-linux-x64.tar.gz ${base}/trc/system_test/release/ubuntu_x86 || exit 1
  #cp output/mindspore-lite-${version}-converter-linux-x64.tar.gz  ${base}/trc/system_test/release/ubuntu_x86 || exit 1
fi

mkdir -p ${base}/trc/system_test/train_io
pushd ${base}/mindspore/lite/test/st/
if [[ "${create_pb}" == "1" ]]; then
#    ./run_net_export.sh -m ${base}/trc/system_test -c ${base}/trc/models_ms_train.cfg ${epoch_num}
    cd ${base}/mindspore/lite/examples/export_models
    ./prepare.sh -i -d mindspore/mindspore-gpu:1.2.0 -c ${base}/trc/models_ms_train.cfg
    cd -
fi

function run_script() {
  ./scripts/run_net_train.sh -r ${base}/trc/system_test/release \
    -m  ${base}/mindspore/lite/examples/export_models/mindir \
    -c ${base}/trc/models_ms_train.cfg \
    -i ${base}/mindspore/lite/examples/export_models/train_io \
    -e ${backend} \
    -d 66J0218B22000854 -q 2 ${epoch_num} ${valgrind}
  if [ "$?" == 0 ] ; then
    echo "Execution Success"
  else
    echo "****** Execution failure *******"
  fi
}

run_script_lock() {
(
  echo "wait for lock..."
  flock 200
  run_script
) 200> /var/lock/mylock
}

backend=x86-train
run_script
backend=arm64_train
run_script_lock
backend=arm32_train
run_script_lock
popd
popd

