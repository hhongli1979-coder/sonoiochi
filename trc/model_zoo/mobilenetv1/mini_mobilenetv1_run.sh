MODEL="mini_mobilenetv1"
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
docker run -it --user $(id -u):$(id -g) -w $PWD --runtime=nvidia -v /home/$USER:/home/$USER -v /opt/share:/opt/share --privileged=true mindspore_dev:5 python $MODEL"_export.py" &&
	
echo "============Converting=========" &&
$CONVERTER --fmk=MINDIR --trainModel=true --modelFile=$MODEL"_tod.mindir" --outputFile=$MODEL"_tod" 

echo "============Running============" 
$NET_RUNNER -f $MODEL"_tod.ms" -e 1000 -d "/opt/share/dataset/MNIST"

