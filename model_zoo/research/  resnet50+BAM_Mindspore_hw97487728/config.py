imagenetCfg = {
    'lr':                          0.1,
    'max_iter':                    100000,
    'data_path':                   '',
    'momentum':                    0.9,
    'weight_decay':                1e-4,
    'save_checkpoint_steps':       10000,
    'keep_checkpoint_max':         10,
    'model_name':                  'resnet_cam',
    'epoch':                       5,
    'att-type':                    'CBAM',  # ['BAM', 'CBAM']
    'batch_size':                  16,
    'save_path':                   '',
}
