rm -rf ms-graphs ge-graphs ge.log
export MS_ENABLE_GE=1
export MS_GE_TRAIN=1
export DUMP_GE_GRAPH=1
export DUMP_GRAPH_PATH="./ge-graphs"

python test_add.py &> ge.log &

#python test_conv.py &> ge.log &