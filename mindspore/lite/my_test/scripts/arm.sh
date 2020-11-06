gpu=$1
debug=$2
mode=$3
PROJECT_DIR=/mnt/data/workspace/OpenAI/Huawei/mindspore

xpu="cpu"
xpu_arg=""
if [[ "X$gpu" = "Xgpu" ]]; then
    xpu="gpu"
    xpu_arg=" -e gpu"
fi

debug_arg=""
if [[ "X$debug" = "Xdebug" ]]; then
    debug_arg=" -d"
fi

inc_arg=""
if [[ "X$mode" = "Xfull" ]]; then
    inc_arg=""
else
    inc_arg=" -i"
fi

cd ${PROJECT_DIR}
echo "bash build.sh -I arm64 -j10 ${inc_arg} ${xpu_arg} ${debug_arg}"
bash build.sh -I arm64 -j10 ${inc_arg} ${xpu_arg} ${debug_arg}
adb -s MDX0220522037186 push ${PROJECT_DIR}/mindspore/lite/build/tools/benchmark/benchmark /data/local/tmp/new/
adb -s MDX0220522037186 push ${PROJECT_DIR}/mindspore/lite/build/src/lib*.so /data/local/tmp/new/
adb -s MDX0220522037186 logcat -c
echo "done"

