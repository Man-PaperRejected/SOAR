"""SOAR (Swin-T) Stage-2 semi-supervised config for DIOR (16 Base + 4 Novel, HBB)."""

_base_ = ['./soar_swint_dior_stage1.py']

model = dict(
    soar_cfg=dict(
        refiner_replace_prob=0.25,
        refiner_weight=0.5,
        use_precomputed_pseudo=True,
        merge_online_refiner_pseudo=False,
        unsup_weight=0.8,
        pseudo_score_threshold=0.55,
        pseudo_nms_threshold=0.5,
        pseudo_min_size=0.005,
        pseudo_topk=50))

pack_meta_keys = ('img_id', 'img_path', 'ori_shape', 'img_shape',
                  'scale_factor', 'flip', 'flip_direction', 'is_unlabeled')

labeled_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(800, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5, direction=['horizontal', 'vertical']),
    dict(type='mmdet.MarkUnlabeled', is_unlabeled=False),
    dict(type='PackDetInputs', meta_keys=pack_meta_keys),
]
unlabeled_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(800, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5, direction=['horizontal', 'vertical']),
    dict(type='PhotoMetricDistortion'),
    dict(type='mmdet.MarkUnlabeled', is_unlabeled=True),
    dict(type='PackDetInputs', meta_keys=pack_meta_keys),
]

unlabeled_ann_file = 'work_dirs/soar/data/dior/dior_unlabeled_vlm_pseudo_r1.json'

train_dataloader = dict(
    _delete_=True,
    batch_size=4,
    num_workers=6,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(
        type='mmdet.MultiSourceSampler',
        batch_size=4,
        source_ratio=[1, 1],
        shuffle=True,
        seed=3407),
    dataset=dict(
        type='mmdet.ConcatDataset',
        datasets=[
            dict(
                type='CocoDataset',
                data_root='',
                ann_file='work_dirs/soar/data/dior/dior_labeled_base.json',
                data_prefix=dict(img='/data/Dataset/DOTA_DIOR/DD/train2017/'),
                metainfo=_base_.metainfo,
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=labeled_pipeline),
            dict(
                type='CocoDataset',
                data_root='',
                ann_file=unlabeled_ann_file,
                data_prefix=dict(img='/data/Dataset/DOTA_DIOR/DD/train2017/'),
                metainfo=_base_.metainfo,
                filter_cfg=dict(filter_empty_gt=False, min_size=32),
                pipeline=unlabeled_pipeline),
        ]))

train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=8000,
    val_interval=1600)

optim_wrapper = dict(optimizer=dict(lr=5e-5), accumulative_counts=2)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.05, by_epoch=False, begin=0, end=200),
    dict(
        type='MultiStepLR',
        begin=0,
        end=8000,
        by_epoch=False,
        milestones=[6000],
        gamma=0.1),
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=1600,
        max_keep_ckpts=3,
        save_best='gzsd/HM',
        rule='greater',
        save_last=True))

load_from = 'work_dirs/soar/dior_stage1/epoch_18.pth'
work_dir = 'work_dirs/soar/dior_stage2'
