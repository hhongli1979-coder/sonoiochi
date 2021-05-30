export ANDROID_NDK=/opt/tools/android-ndk-r21d
export HWHIAI_DDK=/opt/tools/hwhiai-ddk-100.500.010.010
version=1.2.0
PATH=$PATH:/opt/tools/platform-tools
DOCKER=mindspore_build:210311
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
pushd ${base}
mkdir -p ${base}/trc/system_test/release/android_aarch64 || exit 1
mkdir -p ${base}/trc/system_test/release/android_aarch32 || exit 1
mkdir -p ${base}/trc/system_test/release/ubuntu_x86 || exit 1
mkdir -p ${base}/trc/ops_test/train_io
mkdir -p ${base}/trc/ops_test/mindir
cp output/mindspore-lite-${version}-train-android-aarch64.tar.gz ${base}/trc/system_test/release/android_aarch64 || exit 1
cp output/mindspore-lite-${version}-train-android-aarch32.tar.gz ${base}/trc/system_test/release/android_aarch32 || exit 1
cp output/mindspore-lite-${version}-train-linux-x64.tar.gz ${base}/trc/system_test/release/ubuntu_x86 || exit 1
cp output/mindspore-lite-${version}-train-converter-linux-x64.tar.gz  ${base}/trc/system_test/release/ubuntu_x86 || exit 1
popd

pushd models_train
if [[ "${create_pb}" == "1" ]]; then
    docker run  --user "$(id -u):$(id -g)" -w $PWD --runtime=nvidia -v /home/$USER:/home/$USER --privileged=true ${DOCKER} /bin/bash -c "python export_all_ops.py ${epoch_num} && chmod 666 ../mindir/*.mindir"
fi

pushd ${base}/mindspore/lite/test
(
echo "wait for lock..."
flock 200
    ./run_net_train.sh -r ${base}/trc/system_test/release \
   -c ${base}/trc/ops_test/ops_train.cfg \
   -M ${base}/trc/ops_test/mindir \
   -i ${base}/trc/ops_test/train_io \
  -d 66J0218B22000854 -q 1 ${epoch_num} ${valgrind}
) 200> /var/lock/mylock
 popd
 popd


