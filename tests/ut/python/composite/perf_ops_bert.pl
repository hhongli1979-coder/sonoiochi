#!/usr/bin/perl
require "common.pl";

use 5.010;

$cmd = "python bert-clue/run_pretrain.py --backend='ms'";

# single op
reinit();
perf("base");

reinit();
perf(biasadd());

reinit();
perf(gelu());

reinit();
perf(layernorm());

reinit();
perf(logsoftmax());

reinit();
perf(tanh());

reinit();
perf(MaximumGrad);

reinit();
perf(MinimumGrad);

# composite ops
reinit();
perf(biasadd(), gelu(), layernorm(), logsoftmax(), tanh());

