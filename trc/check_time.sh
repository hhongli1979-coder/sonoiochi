base=`git rev-parse --show-toplevel`
device_id=66J0218B22000854
#device_id=MUN0218A15000284
epoch_num=10
work_dir=/data/local/yoni
adb=/opt/tools/platform-tools/adb
model_name=mobilenetv2
threads=1
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
in_folder=${base}/trc/system_test/train_io


function run_arm() {
if [ "${save_inference}" = "1" ]; then
   inference="${work_dir}/${model_name}_infer"
fi
${adb} -s ${device_id} shell "mkdir -p ${work_dir}"
#push application
${adb} -s ${device_id} push ${app_path} ${work_dir}
#push input data
${adb} -s ${device_id} push ${in_folder}/${model_name}_input*.bin ${work_dir}
${adb} -s ${device_id} push ${in_folder}/${model_name}_output*.bin ${work_dir}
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
        LD_LIBRARY_PATH=. ./benchmark_train \
        --epochs=${epoch_num} \
        --modelFile=${model_name}_${model_name_suffix}.ms \
        --inDataFile=${model_name}_input \
        --expectedDataFile=${model_name}_output \
        --exportFile="" \
        --timeProfiling=false \
        --layerCheckSum=false \
	      --enableFp16=${enableFp16} \
        --inferenceFile="${inference}" \
        --numThreads=${threads} \
        --lossName=${loss_name}
ENDM
   )
echo ${adb_cmd}
${adb} -s ${device_id} shell "${adb_cmd}"
}

function run_arm_lock() {
    if [ "$device_id" = "66J0218B22000854" ]; then
    (
        echo "wait for lock..."
        flock --verbose 200
        run_arm
    ) 200> /var/lock/mylock
    else
    run_arm
    fi
}


function run_pc() {
   if [ "${save_inference}" = "1" ]; then
   inference=${base}/mindspore/lite/test/st/benchmark_train_test/${model_name}_infer
   fi
   ${debug} ${app_path} \
   --epochs=${epoch_num} \
   --modelFile=${model_path} \
   --inDataFile="${in_folder}/${model_name}_input" \
   --expectedDataFile="${in_folder}/${model_name}_output" \
   --layerCheckSum=true \
   --timeProfiling=true \
   --numThreads=${threads} \
   --inferenceFile=${inference} \
   --lossName=${loss_name}
}

platform="arm"
enableFp16="false"
save_inference=0
inference=""
loss_name="StridedSlice-op2294,StridedSlice-op2258,StridedSlice-op2222"  # yolo real data, with batchNorm
# loss_name="StridedSlice-op573,StridedSlice-op537,StridedSlice-op501" # yolo real data, without batchNorm
loss_name="StridedSlice-op1007,StridedSlice-op971,StridedSlice-op935" # yolo real data, with batchNorm docker 210712
# loss_name="StridedSlice-op585,StridedSlice-op549,StridedSlice-op513" # yolo real data, without batchNorm docker 210712
# loss_name="StridedSlice-op350" 
loss_name="StridedSlice-op928,StridedSlice-op892,StridedSlice-op856"
# loss_name="StridedSlice-op927,StridedSlice-op891,StridedSlice-op855" # Adam
loss_name=""
model_name_suffix="train"
while getopts "fhi:t:pdve:m:Fob" opt; do
    case ${opt} in
        e)
           epoch_num=${OPTARG}
           echo "epoch is ${epoch_num}"
           ;;
        t)
            threads=${OPTARG}
            echo "threads is ${OPTARG}"
            ;;
        d)
            debug="gdb --args"
            echo "gdb mode"
            platform="pc"
            ;;
        i)
           in_folder=${OPTARG}
           echo "in folder is {in_folder}"
           ;;
        v)
           debug="valgrind --leak-check=full --track-origins=yes" # --vgdb=yes --vgdb-error=0"
           echo "debug is valgrind"
           platform="pc"
            ;;
        h)
          debug="valgrind --tool=helgrind"
          echo "debug is valgrind -t helgrind"
          platform="pc"
          ;;
        p)
           platform="pc"
           ;;
        f) 
            platform="pc"
            debug="perf record -e cycles"
            ;; 
        F)
           save_inference=1
           echo "check save inference"
           ;;
        m)
           model_name=${OPTARG}
           echo " model name is ${model_name}"
           ;;
   	  o)
	       enableFp16="true"
	       echo "enable fp16"
	       ;;
        l)
          loss_name=${OPTARG}
          echo "loss name is ${loss_name}"
          ;;
        b)
          model_name_suffix="fwd"
          echo "Run inference model"
          ;;

        ?)
            echo "unknown para"
            exit 1;;
    esac
done
model_path=${base}/mindspore/lite/test/st/benchmark_train_test/${model_name}_${model_name_suffix}.ms

if [ ${platform} = "pc" ]; then 
        run_pc
else
       run_arm_lock
fi

