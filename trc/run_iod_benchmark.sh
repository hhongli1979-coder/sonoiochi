base=`git rev-parse --show-toplevel`
app_path=${base}/mindspore/lite/build/tools/benchmark/benchmark
device_id=MUN0218929013491
work_dir=/data/local/$USER
adb=/opt/tools/platform-tools/adb
models_folder=/opt/share/server_models/hiai
converted_folder=/opt/share/server_models/converted_models
release=${base}/trc/system_test/release
version=1.6.1

function file_fmt() {
 model=$1
 ext="${model##*.}"
 fname="${model%.*}"
 model_path=${models_folder}/${model}
 weight_path=${models_folder}/${fname}.caffemodel
 case ${ext} in
   'tflite')
    fmt=TFLITE
    ;;
   
   'mindir')
    fmt=MINDIR
    ;;
   
   'onnx')
    fmt=ONNX
    ;;
   
   'prototxt')
    fmt=CAFFE
    weightParam="--weightFile=${weight_path}"
    ;;
   
   'ms')
    fmt=MS
    ;;
   
   ?)
    echo "file extension ${ext} not known"
    exit 1
    ;;
  esac
  echo "fmk=${fmt}"
}

run_arm() {
${adb} -s ${device_id} shell "mkdir -p ${work_dir}"
#push application
${adb} -s ${device_id} push ${app_path} ${work_dir}
#push input data
${adb} -s ${device_id} push ${in_folder}/${model}.ms.bin* ${work_dir}
${adb} -s ${device_id} push ${out_folder}/${model}_ms.out ${work_dir}
#push model
${adb} -s ${device_id} push ${model_path} ${work_dir}
#push libraries
${adb} -s ${device_id} push ${base}/mindspore/lite/build/src/libmindspore-lite.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build//minddata/libminddata-lite.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build/_deps/jpeg_turbo-src/_build/libjpeg.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build/_deps/jpeg_turbo-src/_build/libturbojpeg.so ${work_dir}

${adb} -s ${device_id} push /opt/tools/hwhiai-ddk-100.500.010.010/sample/huawei-hiaifoundation-ironline-android-cpp-demo/IR_Demo_Soure_Code/app/libs/arm64-v8a/libhiai.so ${work_dir}
${adb} -s ${device_id} push /opt/tools/hwhiai-ddk-100.500.010.010/sample/huawei-hiaifoundation-ironline-android-cpp-demo/IR_Demo_Soure_Code/app/libs/arm64-v8a/libhiai_ir.so ${work_dir}
${adb} -s ${device_id} push /opt/tools/hwhiai-ddk-100.500.010.010/sample/huawei-hiaifoundation-ironline-android-cpp-demo/IR_Demo_Soure_Code/app/libs/arm64-v8a/libhiai_ir_build.so ${work_dir}
adb_cmd=$(cat <<-ENDM
        cd ${work_dir} ; \
        LD_LIBRARY_PATH=. ./benchmark \
        --modelFile=${model}.ms \
        ${param}
ENDM
   )
echo ${adb_cmd}
${adb} -s ${device_id} shell "${adb_cmd}"
}
while getopts 'vao' opt; do
 case "${opt}" in  
  'v')
     debug=valgrind
     ;;
  'a')
     device=arm
    ;;
  'o')
     float16=y
     ;;
esac
done
shift $((OPTIND-1))


echo file=$1
file_fmt $1
cvparam=""
if [ "${fmt}" != "MS" ]; then
  cvparam="${weightParam}"
  LD_LIBRARY_PATH=${release}/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/lib \
  ${release}/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/converter/converter_lite \
    --fmk=${fmt} ${cvparam} \
    --modelFile=${model_path} \
    --outputFile=${converted_folder}/${fname}.ms
  if [ "$?" != "0" ];  then
  echo "cannot convert ${file}"
  exit 1
  fi
fi
echo model=${fname}
files=("${models_folder}/input_output/input/${fname}.ms.bin*")
if [ "${float16}" = "y" ]; then
  param="--enableFp16=true "
fi
in_folder=${models_folder}/input_output/input
out_folder=${models_folder}/input_output/output
if [ -e ${files[0]} ]; then
  in_out="--inDataFile=${in_folder}/${fname}.ms.bin --benchmarkDataFile=${out_folder}/${fname}.ms.out" 
else
  in_out="--inputShapes=1,1,1,100:1,64,64,3"
fi

if [ "${device}" = "arm" ]; then
 in_folder=${work_dir}
 out_folder=${work_dir}
 in_out="--inDataFile=${in_folder}/${fname}.ms.bin --benchmarkDataFile=${out_folder}/${fname}.ms.out" 
 param="${param} ${in_out}"
 run_arm
else
param="${param} ${in_out}"
LD_LIBRARY_PATH=mindspore/lite/build/src \
  ${debug} mindspore/lite/build/tools/benchmark/benchmark --modelFile=${converted_folder}/${fname}.ms ${param} --loopCount=10 --warmUpLoopCount=3
fi
