#!/usr/bin/perl
require "common.pl";

use 5.010;

$cmd = "python bert-clue/run_pretrain.py --epoch_size=2 --schema_dir=/usr/local/share/mindspore_dataset/bert/ci-dataset/zh-wiki-128/datasetSchema.json --data_dir=/usr/local/share/mindspore_dataset/bert/ci-dataset/zh-wiki-128/small_dataset --data_sink_steps=10";

# single op
# reinit();
# perf("base");
# reinit();

# reinit();
# perf(biasadd());
# reinit();

# reinit();
# perf(gelu());
# reinit();

# reinit();
# perf(layernorm());
# reinit();

# reinit();
# perf(logsoftmax());
# reinit();

# reinit();
# perf(tanh());
# reinit();

# composite ops
# reinit();
# perf(MaximumGrad);
# reinit();

# reinit();
# perf(MinimumGrad);
# reinit();

#reinit();
#perf(BiasAddGrad());
#reinit();

# reinit();
# perf(softmax());
# reinit();

# composite ops
# reinit();
# perf(biasadd(), gelu(), layernorm(), logsoftmax(), tanh());
# reinit();

# for ci
reinit();
perf(gelu(), tanh(), softmax(), MaximumGrad(), MinimumGrad());
reinit();
