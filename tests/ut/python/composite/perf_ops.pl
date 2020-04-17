#!/usr/bin/perl

use 5.010;

$cmd = "python test_net.py --do_train=1 --dataset_path=/home/workspace/mindspore_dataset --epoch_size=2";

$log1 = "log1";

sub run_res {
    system("${cmd} > ${log1} 2> /dev/null");
}

sub get_compile_res {
    open LOG1, "<", $log1;
    my $res = "", $total, $emit;
    while(<LOG1>) {
        chomp;
        if (/TotalTime = ([0-9\.]+),/) {
            $total = $1;
        }
        if (/\[task_emit\]: ([0-9\.]+)/) {
            $emit = $1;
        }
    }
    $res = sprintf "%.3f", $total - $emit;
    close LOG1;
    return $res;
}

sub get_res {
    open LOG1, "<", $log1;
    my $res = "";
    while(<LOG1>) {
        chomp;
        if (/per step time: ([0-9\.]+)/) {
            $res = sprintf "%.3f", $1;
        }
    }
    close LOG1;
    return $res;
}

sub perf {
    my $stage = join("_", @_);
    my $result = "Perf $stage";
    my $compile = "Compile $stage";
    for (my $i = 1; $i < 4; $i++) {
        print "Running ${stage} loop ${i}: ";
        run_res();
        my $res = get_res();
        my $cmpl = get_compile_res();
        if ($res eq "") {
            say "failed!";
            print "storing log: ";
            system("git diff >> ${log1}");
            system("mv -v ${log1} ${log1}.${stage}.${i}");
            $result = "${result} failed!";
            $compile = "${compile} failed!";
            last;
        }
        say "run:${res} compile:${cmpl}";
        $result = "${result} ${res}";
        $compile = "${compile} ${cmpl}";
        print "storing log: ";
        system("git diff >> ${log1}");
        system("mv -v ${log1} ${log1}.${stage}.${i}");
        say;
    }
    say $result;
    say $compile;
}

$resnet = "networks/resnet.py";
$testnet = "test_net.py";

sub reinit {
    system("git checkout ${resnet}");
    system("git checkout ${testnet}");
}

sub relu {
    system("sed -i '/g_relu = P.ReLU()/s/^/#&/' ${resnet}");
    system("sed -i '/g_relu = ReLU()/s/^#//' ${resnet}");
    return "ReLU";
}

sub biasadd {
    system("sed -i '/g_dense = nn.Dense/s/^/#&/' ${resnet}");
    system("sed -i '/g_dense = Dense/s/^#//' ${resnet}");
    return "BiasAdd";
}

sub bn {
    system("sed -i '/g_bn = nn.BatchNorm2d/s/^/#&/' ${resnet}");
    system("sed -i '/g_bn = BatchNorm2d/s/^#//' ${resnet}");
    return "BatchNorm2d";
}

sub mean {
    system("sed -i '/g_mean = P.ReduceMean/s/^/#&/' ${resnet}");
    system("sed -i '/g_mean = Mean/s/^#//' ${resnet}");
    system("sed -i 's/#x = self.pool\(x\)/x = self.pool\(x\)/' ${resnet}");
    system("sed -i 's/x = self.pool\(x,/#&/' ${resnet}");
    return "Mean";
}

sub mm {
    system("sed -i '/g_momentum = nn.Momentum/s/^/#&/' ${testnet}");
    system("sed -i '/g_momentum = Momentum/s/^#//' ${testnet}");
    return "Momentum";
}

sub logits {
    system("sed -i '/g_softmaxlogits = P.SoftmaxCrossEntropyWithLogits/s/^/#&/' ${testnet}");
    system("sed -i '/g_softmaxlogits = SoftmaxCrossEntropyWithLogits/s/^#//' ${testnet}");
    return "SoftmaxCrossEntropyWithLogits";
}

# single op
reinit();
perf("base");

reinit();
perf(relu());

reinit();
perf(biasadd());

reinit();
perf(bn());

reinit();
perf(mm());

reinit();
perf(mean());

reinit();
perf(logits());

# composite ops
reinit();
perf(relu(), biasadd(), mm(), logits());

reinit();
perf(relu(), biasadd(), mm(), mean(), logits());
