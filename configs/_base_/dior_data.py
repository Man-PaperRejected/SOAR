"""DIOR 16+4 HBB COCO data config (800x800)."""

data_root = ''
classes = (
    'ground-track-field', 'stadium', 'dam', 'chimney', 'storage-tank',
    'bridge', 'baseball-field', 'small-vehicle', 'trainstation',
    'tennis-court', 'windmill', 'harbor', 'ship', 'basketball-court',
    'Expressway-Service-area', 'airport', 'overpass', 'airplane',
    'Expressway-toll-station', 'golf-field')
novel_classes = ('airport', 'basketball-court', 'ground-track-field', 'windmill')
base_classes = tuple(c for c in classes if c not in novel_classes)
metainfo = dict(classes=classes)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(800, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5, direction=['horizontal', 'vertical']),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(800, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor')),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=6,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='work_dirs/soar/data/dior/dior_labeled_base.json',
        data_prefix=dict(img='/data/Dataset/DOTA_DIOR/DD/train2017/'),
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='work_dirs/soar/data/dior/dior_val_fast500.json',
        data_prefix=dict(img='/data/Dataset/DOTA_DIOR/DD/val2017/'),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=False,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='work_dirs/soar/data/dior/dior_val_gzsd.json',
        data_prefix=dict(img='/data/Dataset/DOTA_DIOR/DD/val2017/'),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline))

val_evaluator = dict(
    type='GZSDCocoMetric',
    ann_file='work_dirs/soar/data/dior/dior_val_fast500.json',
    metric='bbox',
    base_classes=base_classes,
    novel_classes=novel_classes,
    format_only=False)
test_evaluator = dict(
    type='GZSDCocoMetric',
    ann_file='work_dirs/soar/data/dior/dior_val_gzsd.json',
    metric='bbox',
    base_classes=base_classes,
    novel_classes=novel_classes,
    format_only=False)
