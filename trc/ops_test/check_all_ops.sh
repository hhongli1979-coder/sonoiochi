export ANDROID_NDK=/opt/tools/android-ndk-r21d
export HWHIAI_DDK=/opt/tools/hwhiai-ddk-100.500.010.010
version=1.1.0
PATH=$PATH:/opt/tools/platform-tools
while getopts "ev" opt; do
    case ${opt} in
        e)
          create_pb=1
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
version=1.1.0
pushd ${base}
mkdir -p ${base}/trc/system_test/release/android_aarch64 || exit 1
mkdir -p ${base}/trc/system_test/release/android_aarch32 || exit 1
mkdir -p ${base}/trc/system_test/release/ubuntu_x86 || exit 1
mkdir -p ${base}/trc/system_test/mindir
mkdir -p ${base}/trc/system_test/train_io
cp output/mindspore-lite-${version}-train-android-aarch64.tar.gz ${base}/trc/system_test/release/android_aarch64 || exit 1
cp output/mindspore-lite-${version}-train-android-aarch32.tar.gz ${base}/trc/system_test/release/android_aarch32 || exit 1
cp output/mindspore-lite-${version}-train-linux-x64.tar.gz ${base}/trc/system_test/release/ubuntu_x86 || exit 1
cp output/mindspore-lite-${version}-train-converter-linux-x64.tar.gz  ${base}/trc/system_test/release/ubuntu_x86 || exit 1
pushd ${base}/mindspore/lite/test

if [[ "${create_pb}" == "1" ]]; then
    ./run_net_export.sh -c  ${base}/trc/ops_test/ops_train.cfg -m ${base}/trc/ops_test ${epoch_num} 
fi

(
echo "wait for lock..."
flock 200
    ./run_net_train.sh -r ${base}/trc/system_test/release \
   -c ${base}/trc/ops_test/ops_train.cfg \
   -m ${base}/trc/ops_test/ \
   -i ${base}/trc/ops_test/train_io \
  -d 66J0218B22000854 -q 1 ${epoch_num} ${valgrind}
) 200> /var/lock/mylock
 popd
 popd


