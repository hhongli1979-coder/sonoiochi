export ANDROID_NDK=/opt/tools/android-ndk-r21d
export HWHIAI_DDK=/opt/tools/hwhiai-ddk-100.500.010.010
version=1.2.0
DOCKER=mindspore_build:210311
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

function MS_PRINT_TESTCASE_END_MSG() {
    echo -e "-----------------------------------------------------------------------------------------------------------------------------------"
}

function Print_Result() {
    MS_PRINT_TESTCASE_END_MSG
    while read line; do
        arr=("${line}")
        if [ ! -z "${arr[0]}" ]; then
          printf "%-8s %-10s %-40s %-7s\n" ${arr[0]} ${arr[1]} ${arr[2]} ${arr[3]}
        fi
    done < $1
    MS_PRINT_TESTCASE_END_MSG
}
export_result_file=export_result.txt
echo ' ' > ${export_result_file}


epoch_num=1
base=`git rev-parse --show-toplevel`
export CLOUD_MODEL_ZOO=${base}/model_zoo/
pushd ${base}
mkdir -p ${base}/trc/system_test/release/android_aarch64 || exit 1
mkdir -p ${base}/trc/system_test/release/android_aarch32 || exit 1
mkdir -p ${base}/trc/system_test/release/ubuntu_x86 || exit 1
mkdir -p ${base}/trc/ops_test/train_io
cp output/mindspore-lite-${version}-train-android-aarch64.tar.gz ${base}/trc/system_test/release/android_aarch64 || exit 1
cp output/mindspore-lite-${version}-train-android-aarch32.tar.gz ${base}/trc/system_test/release/android_aarch32 || exit 1
cp output/mindspore-lite-${version}-train-linux-x64.tar.gz ${base}/trc/system_test/release/ubuntu_x86 || exit 1
cp output/mindspore-lite-${version}-train-converter-linux-x64.tar.gz  ${base}/trc/system_test/release/ubuntu_x86 || exit 1

popd

pushd "models_train"
if [[ "${create_pb}" == "1" ]]; then
  while read line; do
    LFS=" " read -r -a line_array <<< ${line}
    model_name=${line_array[0]}
    if [[ $model_name == \#* ]]; then
      continue
    fi
    echo 'exporting' ${model_name}
    docker run -w $PWD --runtime=nvidia -v /home/$USER:/home/$USER --privileged=true ${DOCKER} /bin/bash -c "CLOUD_MODEL_ZOO=${CLOUD_MODEL_ZOO} PYTHONPATH=${CLOUD_MODEL_ZOO} python ${model_name}_train_export.py ${epoch_num} && chmod 444 ${model_name}_train.mindir"
    if [ $? = 0 ]; then
      export_result='export mindspore '${model_name}'_train_export pass';echo ${export_result} >> ${export_result_file}
    else
      export_result='export mindspore '${model_name}'_train_export failed';echo ${export_result} >> ${export_result_file}
    fi
  done < "../ops_train.cfg"
fi
Print_Result ${export_result_file}
rm ${export_result_file}


pushd ${base}/mindspore/lite/test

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


