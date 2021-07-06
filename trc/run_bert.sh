#!/bin/bash
base=`git rev-parse --show-toplevel`
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
in_folder=${base}/trc/system_test/train_io
model=tinybert
image=mindspore/mindspore-gpu:1.2.0
models_path=${base}/trc/system_test/models_train
pdb_cmd=$(cat <<-ENDM
    b mindspore/ops/primitive.py:557
    commands 1
    p op_name
    p args[0].shape
    p args[0].asnumpy().sum()
    p args[1].shape
    p output.shape
    p output.dtype
    p output.asnumpy().sum()
    continue
ENDM
)
echo ${pdb_cmd} > ${models_path}/.pdbrc

if [ "$1" = "export" ]; then
   docker run --user "$(id -u):$(id -g)" \
   --env CLOUD_MODEL_ZOO=${base}/model_zoo/ -w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
   -v /opt/share:/opt/share \
   --privileged=true \
   ${image}  python -m pdb ${models_path}/${model}_train_export.py | tee bert.txt
  if [ "$?" != "0" ]; then
    echo "fail in export"
    exit 1
   fi
fi

lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-1.2.0-linux-x64
model_name=${models_path}/${model}_train.mindir
LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
    ${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-1.2.0-linux-x64/tools/converter/converter/converter_lite \
    --fmk=MINDIR --trainModel=true --modelFile=${model_name} --outputFile=${model_name}
    #trc/run_converter.sh ${models_path}/$1_train.mindir
if [ "$?" != "0" ]; then
    echo "failed convert on ${model_name}"
    exit 1
fi

echo "copy file"
rm -f ${base}/mindspore/lite/test/st/benchmark_train_test/${model}_train.ms
cp ${models_path}/${model}_train.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/${model}_train.ms

inputs="${in_folder}/${model}_input"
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
           echo " model name is ${model}"
           ;;
        ?)
            echo "unknown para"
            exit 1;;
    esac
done
model_path=${base}/mindspore/lite/test/st/benchmark_train_test/${model}_train.ms

${debug} ${app_path} \
   --epochs=${epoch_num} \
   --modelFile=${model_path} \
   --inDataFile=${inputs} \
   --expectedDataFile="${in_folder}/${model}_output" \
   --layerCheckSum=true \
   --timeProfiling=true \
   --numThreads=1 \
   --lossName="loss_mse" | tee bert_run.txt