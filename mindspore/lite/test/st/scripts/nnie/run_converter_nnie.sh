#!/bin/bash

# Build x86 tar.gz file for nnie
function Run_Build_x86() {
  export MSLITE_ENABLE_NNIE=on
  export MSLITE_ENABLE_CONVERTER=off
  export MSLITE_ENABLE_TRAIN=off
  bash ${mindspore_top_dir}/build.sh -I x86_64 -j 64
  if [ $? = 0 ]; then
    echo "build x86 for nnie success"
    cp ${mindspore_top_dir}/mindspore/lite/build/tools/converter/nnie/libmslite_nnie_converter.so ${x86_path}/mindspore-lite-${version}-linux-x64/tools/converter/providers/Hi3516D/ || exit 1
    cp ${mindspore_top_dir}/mindspore/lite/build/tools/converter/nnie/data_process/libmslite_nnie_data_process.so ${x86_path}/mindspore-lite-${version}-linux-x64/tools/converter/providers/Hi3516D/ || exit 1
    echo "cp new nnie so to release pkg success"
  else
    echo "build x86 for nnie failed"; return 1
  fi
}

# Build arm32 tar.gz file for nnie
function Run_Build_arm32() {
  # enable hi3516 compile
  export TOOLCHAIN_FILE=${mindspore_top_dir}/cmake/toolchains/himix200.toolchain.cmake
  export TOOLCHAIN_NAME=himix200

  # disable gpu & npu & train
  export MSLITE_GPU_BACKEND=off
  export MSLITE_ENABLE_NPU=off
  export MSLITE_ENABLE_TRAIN=off
  export MSLITE_ENABLE_NNIE=on

  bash ${mindspore_top_dir}/build.sh -I arm32 -j 64
  if [ $? = 0 ]; then
    echo "build arm32 for nnie success"
    cp ${mindspore_top_dir}/mindspore/lite/build/tools/benchmark/benchmark ${arm32_path}/mindspore-lite-${version}-linux-aarch32/providers/Hi3516D/ || exit 1
    cp ${mindspore_top_dir}/mindspore/lite/build/tools/benchmark/nnie/libmslite_nnie.so ${arm32_path}/mindspore-lite-${version}-linux-aarch32/providers/Hi3516D/ || exit 1
    cp ${mindspore_top_dir}/mindspore/lite/build/tools/benchmark/nnie_proposal/libnnie_proposal.so ${arm32_path}/mindspore-lite-${version}-linux-aarch32/providers/Hi3516D/ || exit 1
    echo "cp new nnie so to release pkg success"
  else
    echo "build arm32 for nnie failed"; return 1
  fi
}

# Run converter for NNIE models on x86 platform:
function Run_Converter() {
    # Unzip x86 runtime and converter
    cd ${x86_path} || exit 1
    cd ${x86_path}/mindspore-lite-${version}-linux-x64/ || exit 1

    cp tools/converter/converter/converter_lite ./ || exit 1
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:./tools/converter/lib/:./tools/converter/third_party/glog/lib:./tools/converter/providers/Hi3516D/third_party/opencv-4.2.0:./tools/converter/providers/Hi3516D/third_party/protobuf-3.9.0
    export NNIE_MAPPER_PATH=./tools/converter/providers/Hi3516D/libnnie_mapper.so
    export NNIE_DATA_PROCESS_PATH=./tools/converter/providers/Hi3516D/libmslite_nnie_data_process.so

    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:./runtime/lib/
    export BENCHMARK_PATH=${x86_path}/mindspore-lite-${version}-linux-x64/tools/benchmark/benchmark
    export NNIE_MODEL_NAME=model.ms

    # generate converter_lite config file
    ms_config_file=${x86_path}/converter_for_nnie.cfg
    echo 'plugin_path='${x86_path}'/mindspore-lite-'${version}'-linux-x64/tools/converter/providers/Hi3516D/libmslite_nnie_converter.so' > ${ms_config_file}
    echo -e 'disable_fusion=off\n' >> ${ms_config_file}

    echo ' ' > ${run_converter_log_file}
    rm -rf ${ms_models_path}
    mkdir -p ${ms_models_path}

    # Convert nnie models:
    while read line; do
        nnie_line_info=${line}
        if [[ $nnie_line_info == \#* ]]; then
          continue
        fi
        model_location=`echo ${nnie_line_info}|awk -F ' ' '{print $1}'`
        model_info=`echo ${nnie_line_info}|awk -F ' ' '{print $2}'`
        model_name=${model_info%%;*}
        cp ${models_path}/${model_location}/${model_name}.cfg ./ || exit 1
        echo 'export NNIE_CONFIG_PATH=./'${model_name}'.cfg' >> "${run_converter_log_file}"
        export NNIE_CONFIG_PATH=./${model_name}.cfg
        echo ${model_name} >> "${run_converter_log_file}"
        echo './converter_lite  --fmk=CAFFE --modelFile='${models_path}'/'${model_location}'/model/'${model_name}'.prototxt --weightFile='${models_path}'/'${model_location}'/model/'${model_name}'.caffemodel --configFile='${ms_config_file}' --outputFile='${ms_models_path}'/'${model_name}'' >> "${run_converter_log_file}"
        ./converter_lite  --fmk=CAFFE --modelFile=${models_path}/${model_location}/model/${model_name}.prototxt --weightFile=${models_path}/${model_location}/model/${model_name}.caffemodel --configFile=${ms_config_file} --outputFile=${ms_models_path}/${model_name}
        if [ $? = 0 ]; then
            converter_result='converter CAFFE '${model_name}' pass';echo ${converter_result} >> ${run_converter_result_file}
        else
            converter_result='converter CAFFE '${model_name}' failed';echo ${converter_result} >> ${run_converter_result_file};return 1
        fi
    done < ${models_nnie_config}
}

# Run benchmark on hi3516:
function Run_Hi3516() {
  cd ${arm32_path} || exit 1
  cd ${arm32_path}/mindspore-lite-${version}-linux-aarch32 || return 1

  chmod +x ./providers/Hi3516D/benchmark
  # copy related files to benchmark_test
  cp -a ./providers/Hi3516D/libmslite_nnie.so ${benchmark_test_path}/libmslite_nnie.so || exit 1
  cp -a ./providers/Hi3516D/libnnie_proposal.so ${benchmark_test_path}/libnnie_proposal.so || exit 1
  cp -a ./providers/Hi3516D/benchmark ${benchmark_test_path}/benchmark || exit 1
  cp -a ./runtime/lib/libmindspore-lite.so ${benchmark_test_path}/libmindspore-lite.so || exit 1

  # cp files to nfs shared folder
  echo "start push files to hi3516"
  echo ${device_ip}
  sshpass -p "mindspore@123" scp ${benchmark_test_path}/* root@${device_ip}:/user/nnie/benchmark_test/ || exit 1
  sshpass -p "mindspore@123" ssh root@${device_ip} "cd /user/nnie/benchmark_test; sh run_benchmark_nnie.sh"
  if [ $? = 0 ]; then
    run_result='hi3516: '${model_name}' pass'; echo ${run_result} >> ${run_benchmark_result_file};
  else
    run_result='hi3516: '${model_name}' failed'; echo ${run_result} >> ${run_benchmark_result_file}; exit 1
  fi
}

basepath=$(pwd)
echo ${basepath}
#set -e
mindspore_top_dir=${basepath}/../../../..

# Example:sh run_nnie_nets.sh r /home/temp_test -m /home/temp_test/models -e arm32_3516D -d 192.168.1.1
while getopts "r:m:d:e:" opt; do
    case ${opt} in
        r)
            release_path=${OPTARG}
            echo "release_path is ${release_path}"
            ;;
        m)
            models_path=${OPTARG}
            echo "models_path is ${OPTARG}"
            ;;
        d)
            device_ip=${OPTARG}
            echo "device_ip is ${OPTARG}"
            ;;
        e)
            backend=${OPTARG}
            echo "backend is ${OPTARG}"
            ;;
        ?)
        echo "unknown para"
        exit 1;;
    esac
done

# Print start msg after run testcase
function MS_PRINT_TESTCASE_END_MSG() {
    echo -e "-----------------------------------------------------------------------------------------------------------------------------------"
}

function Print_Converter_Result() {
    MS_PRINT_TESTCASE_END_MSG
    while read line; do
        arr=("${line}")
        printf "%-15s %-20s %-90s %-7s\n" ${arr[0]} ${arr[1]} ${arr[2]} ${arr[3]}
    done < ${run_converter_result_file}
    MS_PRINT_TESTCASE_END_MSG
}

# get release pkg url
read release_pkg_url version <<< "$(python ${basepath}/scripts/nnie/get_release_pkg.py)"
release_pkg_url=${release_pkg_url:2:${#release_pkg_url}-4}
version=${version:1:${#version}-3}
echo "release_pkg_url is ${release_pkg_url}"
echo "mindspore lite version is ${version}"
x86_release_pkg_url=${release_pkg_url}/lite/ubuntu_x86/nnie/3516D/mindspore-lite-${version}-linux-x64.tar.gz
aarch32_release_pkg_url=${release_pkg_url}/lite/linux_aarch32/mindspore-lite-${version}-linux-aarch32.tar.gz

x86_path=${mindspore_top_dir}/release_pkg/ubuntu_x86
rm -rf ${x86_path}
mkdir -p ${x86_path}
echo "x86_path is ${x86_path}"

arm32_path=${mindspore_top_dir}/release_pkg/linux_aarch32
rm -rf ${arm32_path}
mkdir -p ${arm32_path}
echo "arm32_path is ${arm32_path}"

wget -P ${x86_path} ${x86_release_pkg_url} || exit 1
wget -P ${arm32_path} ${aarch32_release_pkg_url} || exit 1

# cp release pkg to corresponding path
cd ${x86_path} || exit 1
tar xf mindspore-lite-${version}-linux-x64.tar.gz || exit 1
cd ${arm32_path} || exit 1
tar xf mindspore-lite-${version}-linux-aarch32.tar.gz || exit 1
rm ${x86_path}/mindspore-lite-${version}-linux-x64.tar.gz || exit 1
rm ${arm32_path}/mindspore-lite-${version}-linux-aarch32.tar.gz || exit 1
rm -rf ${mindspore_top_dir}/mindspore/lite/tools/converter/nnie/third_party/ms_lite || exit 1
rm -rf ${mindspore_top_dir}/mindspore/lite/tools/benchmark/nnie/third_patry/runtime || exit 1
rm -rf ${mindspore_top_dir}/mindspore/lite/tools/benchmark/nnie_proposal/third_patry/runtime || exit 1
mkdir -p ${mindspore_top_dir}/mindspore/lite/tools/converter/nnie/third_party/ms_lite
mkdir -p ${mindspore_top_dir}/mindspore/lite/tools/benchmark/nnie/third_patry/
mkdir -p ${mindspore_top_dir}/mindspore/lite/tools/benchmark/nnie_proposal/third_patry/
cp -r ${x86_path}/mindspore-lite-${version}-linux-x64/* ${mindspore_top_dir}/mindspore/lite/tools/converter/nnie/third_party/ms_lite/ || exit 1
cp -r ${arm32_path}/mindspore-lite-${version}-linux-aarch32/runtime ${mindspore_top_dir}/mindspore/lite/tools/benchmark/nnie/third_patry/ || exit 1
cp -r ${arm32_path}/mindspore-lite-${version}-linux-aarch32/runtime ${mindspore_top_dir}/mindspore/lite/tools/benchmark/nnie_proposal/third_patry/ || exit 1

# build x86
echo "start building x86..."
Run_Build_x86 &
Run_build_x86_PID=$!
sleep 1

wait ${Run_build_x86_PID}
Run_build_x86_status=$?
if [[ ${Run_build_x86_status} = 0 ]];then
    echo "Run build x86 success"
else
    echo "Run build x86 failed"
    exit 1
fi

# build arm32
echo "start building arm32..."
Run_Build_arm32 &
Run_build_arm32_PID=$!
sleep 1

wait ${Run_build_arm32_PID}
Run_build_arm32_status=$?
if [[ ${Run_build_arm32_status} = 0 ]];then
    echo "Run build arm32 success"
else
    echo "Run build arm32 failed"
    exit 1
fi

# Set models config filepath
models_nnie_config=${basepath}/../config/models_nnie.cfg
run_hi3516_script=${basepath}/scripts/nnie/run_benchmark_nnie.sh

# Set ms models output path
ms_models_path=${basepath}/ms_models

# Write converter result to temp file
run_converter_log_file=${basepath}/run_converter_log.txt
echo ' ' > ${run_converter_log_file}

run_converter_result_file=${basepath}/run_converter_result.txt
echo ' ' > ${run_converter_result_file}

# Run converter
echo "start Run converter for NNIE models..."
Run_Converter &
Run_converter_PID=$!
sleep 1

wait ${Run_converter_PID}
Run_converter_status=$?
if [[ ${Run_converter_status} = 0 ]];then
    echo "Run converter for NNIE models success"
    Print_Converter_Result
else
    echo "Run converter for NNIE models failed"
    cat ${run_converter_log_file}
    Print_Converter_Result
    exit 1
fi

# Write benchmark result to temp file
run_benchmark_result_file=${basepath}/run_benchmark_result.txt
echo ' ' > ${run_benchmark_result_file}

# Copy the MindSpore models:
benchmark_test_path=${basepath}/benchmark_test
rm -rf ${benchmark_test_path}
mkdir -p ${benchmark_test_path}
cp -a ${ms_models_path}/*.ms ${benchmark_test_path} || exit 1
cp -a ${models_nnie_config} ${benchmark_test_path} || exit 1
cp -a ${run_hi3516_script} ${benchmark_test_path} || exit 1

if [[ $backend == "all" || $backend == "arm32_3516D" ]]; then
    # Run on hi3516
    Run_Hi3516 &
    Run_hi3516_PID=$!
    sleep 1
fi

if [[ $backend == "all" || $backend == "arm32_3516D" ]]; then
    wait ${Run_hi3516_PID}
    Run_hi3516_status=$?
    # Check benchmark result and return value
    if [[ ${Run_hi3516_status} != 0 ]];then
        echo "Run_hi3516 failed"
        isFailed=1
    else
        echo "Run_hi3516 success"
        isFailed=0
    fi
fi

if [[ $isFailed == 1 ]]; then
    exit 1
fi
exit 0
