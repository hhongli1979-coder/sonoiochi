# Introduction

A parallel transformer library for easy to implement and building networks.



The main benefits are as follows:

- Various Datasets are supported with little code
- The full lifeline of training and prediction is covered such as preprocess, post-process, training and prediction
- Easy to enable parallel training with little modifications.
- Building your own parallel models with little pain using **parallel-transformers**.

# Examples

```python
args = get_args()

ParallelConfig.set_global_parallel_config(dp=1, mp=1)
set_parallel_env(config=ParallelConfig)

pangu_config = PanGUConfig()
pangu = PanGUForGeneration(pangu_config)

tokenizer = Tokenzier()
task = ToyDataset(file_path='/home/mark/下载/dev-v2.0.json',
                  tokenizer=tokenizer,
                  seq_length=64)
ds = task.get_dataset()
ds = ds.batch(args.batch_size)

params = filter_weight_decay_params(pangu.trainable_params(), weight_decay=0.1)

lr = LearningRate(learning_rate=1e-4, end_learning_rate=1e-6,
                  warmup_steps=1000,
                  decay_steps=200000)

optimizer = nn.AdamWeightDecay(params, learning_rate=lr, eps=1e-8, beta1=0.9, beta2=0.95)

callback_size = 2

callback = [
    TimeMonitor(callback_size),
    LossCallBack(callback_size, 0)
]

net_with_cell_wrapper = PanguAlphaTrainOneStepWithLossScaleCell(network=pangu,
                                                                optimizer=optimizer)

model = Model(net_with_cell_wrapper)
model.train(1, ds, callbacks=callback, sink_size=callback_size, dataset_sink_mode=True)


```





# Targets

| Dataset                | Tokneizer                                                | Low Level API                              | Models                         | Training                                                     | Prediction                                      |
| ---------------------- | -------------------------------------------------------- | ------------------------------------------ | ------------------------------ | ------------------------------------------------------------ | ----------------------------------------------- |
| *SQuAD*, *NLI* and ... | English and Chinese tokenizer, vocab training and so on. | Builinding  models based on trainsformers. | PanGu-Alpha, PanGu-Beta, Bert, | Multi-Node Multi Device Training, any mode is supported ( *Data Parllel*, *Model Parallel* and *PipeLine parallel*) | Sampling Including Top P, Top K and Beam Search |



# Structure

![](./doc/overview.png)



