rm -rf ge-graphs ms-graphs ge.log

export DUMP_GE_GRAPH=1
export DUMP_GRAPH_PATH="./ge-graphs"
export MS_ENABLE_GE=1
export MS_GE_TRAIN=1

python test_AssignAdd.py &> ge.log &
