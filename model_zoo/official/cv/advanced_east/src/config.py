from easydict import EasyDict

config = EasyDict({
    'initial_epoch': 0,
    'epoch_num': 144,
    'learning_rate': 1e-3,
    'decay': 5e-4,
    'epsilon': 1e-4,
    'batch_size': 8,
    'ckpt_interval': 2,
    'lambda_inside_score_loss': 4.0,
    'lambda_side_vertex_code_loss': 1.0,
    "lambda_side_vertex_coord_loss": 1.0,
    'max_train_img_size': 256,
    'max_predict_img_size': 256,
    'ckpt_save_max': 10,
    'validation_split_ratio': 0.1,
    'total_img': 9000,
    'data_dir': './icpr/',
    'train_fname': 'train.txt',
    'val_fname': 'val.txt',
    'mindsrecord_train_file': 'advanced-east.mindrecord',
    'mindsrecord_test_file': 'advanced-east-val.mindrecord',
    'results_dir': './results/',
    'origin_image_dir_name': 'images_9000/',
    'train_image_dir_name': 'images_train/',
    'origin_txt_dir_name': 'txt_9000/',
    'train_label_dir_name': 'labels_train/',
    'show_gt_image_dir_name': 'show_gt_images/',
    'show_act_image_dir_name': 'show_act_images/',
    'saved_model_file_path': './saved_model/',
    'last_model_name': 'network31.ckpt',
    'vgg_weights': './src/0-150_5004.ckpt',
    'pixel_threshold': 0.9,
    'iou_threshold': 0.5,
    'feature_layers_range': range(5, 1, -1),
    'feature_layers_num': len(range(5, 1, -1)),
    'pixel_size': 2 ** range(5, 1, -1)[-1],
    'quiet': True,
    'side_vertex_pixel_threshold': 0.9,
    'trunc_threshold': 0.1,
    'predict_cut_text_line': False,
    'predict_write2txt': True,
    'shrink_ratio': 0.2,
    'shrink_side_ratio': 0.6,
    'gen_origin_img': True,
    'draw_gt_quad': False,
    'draw_act_quad': False,
    'ds_sink_mode': True,
    'amp_level': 'O0'
})

cifar_cfg = EasyDict({
    "num_classes": 10,
    "lr": 0.01,
    "lr_init": 0.01,
    "lr_max": 0.1,
    "lr_epochs": '30,60,90,120',
    "lr_scheduler": "step",
    "warmup_epochs": 5,
    "batch_size": 64,
    "max_epoch": 70,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "loss_scale": 1.0,
    "label_smooth": 0,
    "label_smooth_factor": 0,
    "buffer_size": 10,
    "image_size": '224,224',
    "pad_mode": 'same',
    "padding": 0,
    "has_bias": False,
    "batch_norm": True,
    "keep_checkpoint_max": 10,
    "initialize_mode": "XavierUniform",
    "has_dropout": False
})

'''
# in paper it's 0.3, maybe to large to this problem
shrink_ratio = 0.2
# pixels between 0.2 and 0.6 are side pixels
shrink_side_ratio = 0.6
epsilon = 1e-4

num_channels = 3
feature_layers_range = range(5, 1, -1)
# feature_layers_range = range(3, 0, -1)
feature_layers_num = len(feature_layers_range)
# pixel_size = 4
pixel_size = 2 ** feature_layers_range[-1]
locked_layers = False

if not os.path.exists('model'):
    os.mkdir('model')
if not os.path.exists('saved_model'):
    os.mkdir('saved_model')




pixel_threshold = 0.9
side_vertex_pixel_threshold = 0.9
trunc_threshold = 0.1
predict_cut_text_line = False
predict_write2txt = True
'''
