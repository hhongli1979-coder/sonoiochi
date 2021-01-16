from easydict import EasyDict as edict

cityscapes_cfg = edict({
    'name': 'cityscapes',
    'pre_trained': False,
    'lr_rate': 0.0002,
    'beta1': 0.5,
    'beta2': 0.999,
    'batch_size': 1,
    'epoch_size': 50,
    'image_height': 256,
    'image_width': 256,
    'data_path': './cityscapes',
    'device_target': 'GPU',
    'device_id': 0,
    'gen_checkpoint_path': '/home/u20120133/smc/pix2pix/gen_pix2pix_cityscapes.ckpt',
    'dis_checkpoint_path': '/home/u20120133/smc/pix2pix/dis_pix2pix_cityscapes.ckpt'
})
