#!/bin/bash
base=`git rev-parse --show-toplevel`
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
in_folder=${base}/trc/system_test/train_io
model_name=tinybert


inputs="${in_folder}/${model_name}_input1.bin,"
inputs+="${in_folder}/${model_name}_input2.bin,"
inputs+="${in_folder}/${model_name}_input3.bin,"
#inputs+="${in_folder}/${model_name}_input4.bin"


epoch_num=1
threads=1


while getopts "fhi:t:pdve:m:" opt; do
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
        m)
           model_name=${OPTARG}
           echo " model name is ${model_name}"
           ;;
        ?)
            echo "unknown para"
            exit 1;;
    esac
done
model_path=${base}/mindspore/lite/test/benchmark_train_test/${model_name}_train.ms

${debug} ${app_path} \
   --epochs=${epoch_num} \
   --modelFile=${model_path} \
   --inDataFile=${inputs} \
   --expectedDataFile="${in_folder}/${model_name}_output" \
   --layerCheckSum=true \
   --timeProfiling=true \
   --numThreads=${threads} \
   --lossName="loss_mse"