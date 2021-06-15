base=`git rev-parse --show-toplevel`
device_id=MUN0218929013491
work_dir=/data/local/$USER
adb=/opt/tools/platform-tools/adb
models_folder=/opt/share/server_models/hiai
converted_folder=/opt/share/server_models/converted_models
function file_fmt() {
 model=$1
 ext="${model##*.}"
 model_path=${models_folder}/${model}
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
    weightParam="--weightFile=${model_path}.caffemodel"
    ;;
   
   'ms')
    fmt=MS
    ;;
   
   ?)
    echo "file extension ${ext} not known"
    exit 1
    ;;
  esac
}

run_arm() {
${adb} -s ${device_id} shell "mkdir -p ${work_dir}"
#push application
${adb} -s ${device_id} push ${app_path} ${work_dir}
#push input data
${adb} -s ${device_id} push ${in_folder}/${model_name}.ms.bin* ${work_dir}
${adb} -s ${device_id} push ${out_folder}/${model_name}_ms.out ${work_dir}
#push model
${adb} -s ${device_id} push ${model_path} ${work_dir}
#push libraries
${adb} -s ${device_id} push ${base}/mindspore/lite/build/src/libmindspore-lite.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build/src/libmindspore-lite-train.so ${work_dir}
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


while getopts 'va' opt; do
 case "${opt}" in  
  'v')
     debug=valgrind
     ;;
  'a')
     device=arm
    ;;
esac
done
shift $((OPTIND-1))


echo file=$1
file_fmt $1
cvparam=""
if [ "${fmt}" != "MS" ]; then
  cvparam="${weightParam}"
  ${base}/mindspore/lite/build/tools/converter/converter_lite --fmk=${fmt} ${cvparam} --modelFile=${model_path} --outputFile=${converted_folder}/${model}.ms
  if [ "$?" != "0" ];  then
  echo "cannot convert ${file}"
  exit 1
  fi
fi
echo model=${model}
files=("${folder}/input_output/input/${model}.ms.bin*")
echo files=${files}
if [ -e ${files[0]} ]; then
  in_folder=${models_folder}/input_output/input
  param="--inDataFile=${in_folder}/${model}.ms.bin --benchmarkDataFile=${out_folder}/${model}'.ms.out"
  out_folder=${models_folder}/input_output/output
else
  param="${param} --inputShapes=1,1,1,100:1,64,64,3"
fi

if [ "${device}" = "arm" ]; then
 param = "--inDataFile=${model}.ms.bin --benchmarkDataFile=${model}'.ms.out"
 run_arm
else
${debug} mindspore/lite/build/tools/benchmark/benchmark --modelFile=${converted_folder}/${model}.ms ${param} --loopCount=2 --warmUpLoopCount=0
fi
