"""SOAR (Swin-T) Stage-1 config for DIOR (16 Base + 4 Novel, HBB)."""

_base_ = [
    './_base_/swin_t_soar_model.py',
    './_base_/dior_data.py',
    './_base_/runtime.py',
]

model = dict(
    bbox_head=dict(num_classes=20),
    soar_cfg=dict(
        label_spec='resources/mgl_dior_llm_v2.json',
        embedding_path='work_dirs/soar/data/embeddings/mgl_dior_vitl14_llm_v2_weighted.pth',
        class_names=_base_.classes,
        novel_classes=_base_.novel_classes,
        mask_unseen_in_labeled=True,
        use_dbr=True,
        use_laqe=True,
        use_paqs=True,
        paqs_mode='hybrid',
        paqs_alpha=0.5,
        sigma_divisor=3.0,
        prior_weight=5.0,
        prior_pos_weight=10.0,
        prior_dice_weight=0.5,
        refiner_replace_prob=0.5,
        refiner_weight=1.0))

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=18, val_interval=2)
optim_wrapper = dict(optimizer=dict(lr=1e-4), accumulative_counts=2)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.05, by_epoch=False, begin=0, end=200),
    dict(type='MultiStepLR', begin=0, end=18, by_epoch=True, milestones=[14], gamma=0.1),
]
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=2,
        max_keep_ckpts=3,
        save_best='gzsd/HM',
        rule='greater',
        save_last=True))

load_from = 'work_dirs/soar/pretrained/soar_init_from_gdino_swint.pth'
work_dir = 'work_dirs/soar/dior_stage1'
