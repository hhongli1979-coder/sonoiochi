MODEL="googlenet"
CONVERTER="../../../mindspore/lite/build/tools/converter/converter_lite"
if [ ! -f "$CONVERTER" ]; then
    echo "$CONVERTER does not exist."
fi
NET_RUNNER="../../net_demo/net_runner"
if [ ! -f "$NET_RUNNER" ]; then
    echo "$NET_RUNNER does not exist."
fi

PWD=`pwd`
echo $PWD/$MODEL"_export.py"

echo "============Exporting=========="
docker run -it --user $(id -u):$(id -g) -w $PWD --runtime=nvidia -v /home/$USER:/home/$USER -v /opt/share:/opt/share --privileged=true mindspore_dev:8 python $MODEL"_export.py"

echo "============Converting========="
$CONVERTER --fmk=MINDIR --trainModel=true --modelFile=$MODEL"_tod.mindir" --outputFile=$MODEL"_tod" || exit 1

echo "============Running============"
$NET_RUNNER -f $MODEL"_tod.ms" -e 1 -d "/opt/share/dataset/ZQ_dataset/"

