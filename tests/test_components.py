from pathlib import Path
import sys

import pytest
import torch


SOAR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOAR_ROOT))

from soar.head import SOARDINOHead
from soar.metrics import compute_gzsd_summary
from soar.prior import GaussianBoxTarget, PriorMapLoss, RegionalBackgroundPrior
from soar.query_enhancer import (LanguageAwareQueryEnhancer,
                                 PriorAwareQuerySelector)
from soar.refiner import (PriorBoxExtractor, PriorQueryRefiner,
                          filter_pseudo_instances)
from soar.text_embeddings import (MGLProjection, aggregate_mgl_vectors,
                                  deterministic_debug_embeddings,
                                  load_embedding_bundle, load_label_spec,
                                  save_embedding_bundle)


def test_regional_background_prior_padding_pos_and_no_minmax_distortion():
    module = RegionalBackgroundPrior(embed_dims=16, num_heads=4, num_levels=2)
    features = [torch.randn(2, 16, 7, 11, requires_grad=True),
                torch.randn(2, 16, 4, 6, requires_grad=True)]
    masks = [torch.ones(2, 7, 11, dtype=torch.bool),
             torch.ones(2, 4, 6, dtype=torch.bool)]
    masks[0][0, 5:] = False
    masks[1][0, 3:] = False
    fused, levels = module(features, masks)
    assert fused.shape == (2, 7, 11)
    assert [x.shape for x in levels] == [(2, 7, 11), (2, 4, 6)]
    assert torch.count_nonzero(fused[0, 5:]) == 0
    assert torch.isfinite(fused).all() and fused.min() >= 0 and fused.max() <= 1
    assert module.position.shape == (2, 9, 16)
    fused.mean().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in features)
    assert module.position.grad is not None and torch.isfinite(module.position.grad).all()

    # Constant background feature should NOT be stretched to 1.0 by min-max.
    uniform_feat = [torch.ones(1, 16, 6, 6)]
    _, uniform_levels = module(uniform_feat)
    assert uniform_levels[0].max() < 0.99


def test_gaussian_target_empty_peak_overlap_and_multiscale_loss():
    rasterizer = GaussianBoxTarget(compose='sum_clamp')
    boxes = [torch.empty(0, 4),
             torch.tensor([[20., 10., 60., 30.], [30., 15., 70., 35.]])]
    target = rasterizer(boxes, [(40, 80), (40, 80)], (20, 40))
    assert target.shape == (2, 20, 40)
    assert torch.count_nonzero(target[0]) == 0
    assert target[1].max() > .9 and target[1].max() <= 1.0 and torch.isfinite(target).all()

    prediction = torch.zeros_like(target, requires_grad=True)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[0] = False
    loss = PriorMapLoss()(prediction, target, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(prediction.grad).all()

    # Multi-scale loss (Eq. 4)
    p0 = torch.rand(2, 20, 40, requires_grad=True)
    p1 = torch.rand(2, 10, 20, requires_grad=True)
    ms_masks = [torch.ones(2, 20, 40, dtype=torch.bool),
                torch.ones(2, 10, 20, dtype=torch.bool)]
    ms_loss = PriorMapLoss().forward_multiscale(
        [p0, p1], boxes, [(40, 80), (40, 80)], ms_masks, rasterizer)
    ms_loss.backward()
    assert torch.isfinite(ms_loss)
    assert torch.isfinite(p0.grad).all() and torch.isfinite(p1.grad).all()


def test_paqs_peaks_squared_distance_and_fallback():
    selector = PriorAwareQuerySelector(
        alpha=10, peak_threshold=.5, max_peaks=4, selection_mode='distance')
    scores = torch.tensor([[.9, .8, .7], [.9, .8, .7]])
    refs = torch.tensor([[[.1, .1], [.5, .5], [.9, .9]],
                         [[.1, .1], [.5, .5], [.9, .9]]])
    prior = torch.zeros(2, 10, 10)
    prior[0, 8, 8] = 1
    indices, combined, peaks = selector(scores, refs, prior, 2)
    assert indices.shape == (2, 2) and indices[0, 0] == 2 and indices[0, 1] == 1
    assert torch.equal(indices[1], scores[1].topk(2).indices)
    assert len(peaks[0]) == 1 and len(peaks[1]) == 0
    assert all(row.unique().numel() == 2 for row in indices)
    assert torch.isfinite(combined).all()


def test_laqe_broadcast_mask_return_text_gradient_and_disabled():
    visual = torch.randn(2, 5, 16, requires_grad=True)
    text = torch.randn(3, 12, requires_grad=True)
    module = LanguageAwareQueryEnhancer(16, 12, 4, 32)
    mask = torch.tensor([[False, False, True]]).expand(2, -1)
    output, enh_text = module(visual, text, mask, return_text=True)
    assert output.shape == visual.shape
    assert enh_text.shape == (2, 3, 16)
    (output.sum() + enh_text.sum()).backward()
    assert torch.isfinite(visual.grad).all() and torch.isfinite(text.grad).all()
    disabled = LanguageAwareQueryEnhancer(16, 12, 4, enabled=False)
    assert disabled(visual.detach(), text.detach()).data_ptr() == visual.detach().data_ptr()


def test_mgl_aggregation_projection_bias_and_dynamic_swap(tmp_path):
    labels = load_label_spec(SOAR_ROOT / 'resources/multigranular_labels.json')
    for agg in ('weighted', 'avg', 'max', 'original'):
        emb = deterministic_debug_embeddings(labels, 32, seed=4, aggregation=agg)
        assert emb.shape == (20, 32) and torch.isfinite(emb).all()
    first = deterministic_debug_embeddings(labels, 32, seed=4)
    second = deterministic_debug_embeddings(labels, 32, seed=4)
    assert torch.equal(first, second)
    vecs = torch.randn(4, 16)
    assert aggregate_mgl_vectors(vecs, 'weighted', 0.5).shape == (16,)

    names = [item['name'] for item in labels]
    bundle = tmp_path / 'debug.pth'
    save_embedding_bundle(bundle, first, names, debug=True)
    loaded, metadata = load_embedding_bundle(bundle, names)
    assert torch.allclose(loaded, first) and metadata['debug']
    with pytest.raises(ValueError, match='class order mismatch'):
        load_embedding_bundle(bundle, names[::-1])

    proj = MGLProjection(16, loaded)
    assert proj.out_features == 20 and proj.bias is not None
    visual = torch.randn(2, 7, 16, requires_grad=True)
    logits = proj(visual)
    assert logits.shape == (2, 7, 20)
    logits.mean().backward()
    assert torch.isfinite(visual.grad).all() and proj.bias.grad is not None

    # Dynamic vocabulary swap (e.g., 4 novel classes at ZSD eval time)
    novel = torch.randn(4, 32)
    proj.set_text_embeddings(novel)
    assert proj.out_features == 4
    assert proj(visual.detach()).shape == (2, 7, 4)


def test_prior_box_extractor_alg2_groups_and_nms_filter():
    prior = torch.zeros(3, 32, 48)
    prior[0, 4:12, 5:15] = 1
    prior[1, 1:7, 1:8] = 1
    prior[1, 20:30, 32:47] = 1
    extractor = PriorBoxExtractor(
        min_area=8, seed=17, num_noise_groups=2, deterministic_per_call=True)
    one = extractor(prior)
    two = extractor(prior)
    assert len(one[0]) == 2 and len(one[1]) == 4 and len(one[2]) == 0
    for left, right in zip(one, two):
        assert torch.equal(left, right)
        assert torch.all((left >= 0) & (left <= 1))
        assert torch.all(left[:, 2:] > 0)

    # Duplicate overlapping boxes should collapse via NMS.
    dup_logits = torch.tensor([[[5.0, -5.0], [4.0, -5.0], [-5.0, 5.0]]])
    dup_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2],
                               [0.51, 0.51, 0.2, 0.2],
                               [0.2, 0.2, 0.1, 0.1]]])
    pseudo = filter_pseudo_instances(
        dup_logits, dup_boxes, score_threshold=0.5, min_size=0.01,
        topk=10, nms_threshold=0.5)
    assert len(pseudo[0]['boxes']) == 2
    assert set(pseudo[0]['labels'].tolist()) == {0, 1}


def test_refiner_open_vocab_and_pseudo_filter_backward():
    module = PriorQueryRefiner(16, 12, 4, 4, 32, use_open_vocab=True)
    prior_boxes = torch.rand(2, 3, 4).clamp(.05, .95)
    proposals = torch.randn(2, 7, 16, requires_grad=True)
    text = torch.randn(4, 12, requires_grad=True)
    logits, boxes, hidden = module(prior_boxes, proposals, text)
    assert logits.shape == (2, 3, 4) and boxes.shape == (2, 3, 4)
    assert hidden.shape == (2, 3, 16) and torch.all((boxes > 0) & (boxes < 1))
    (logits.mean() + boxes.mean()).backward()
    assert torch.isfinite(proposals.grad).all() and torch.isfinite(text.grad).all()
    pseudo = filter_pseudo_instances(logits, boxes, 0., 0., topk=2, nms_threshold=None)
    assert len(pseudo) == 2 and all(len(x['scores']) == 2 for x in pseudo)
    assert all(not x['boxes'].requires_grad for x in pseudo)


def test_soar_dino_head_split_none_and_loss_refiner():
    head = SOARDINOHead(
        num_classes=4,
        embed_dims=32,
        text_dims=16,
        use_open_vocab_cls=True,
        num_pred_layer=2,
        as_two_stage=True,
        loss_cls=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0))
    head.init_weights()
    cls = torch.randn(1, 2, 5, 4)
    box = torch.rand(1, 2, 5, 4)
    mc, mb, dc, db = SOARDINOHead.split_outputs(cls, box, None)
    assert mc is cls and mb is box and dc is None and db is None

    # Test loss_refiner with valid mask and dynamic vocab swap.
    hidden = torch.randn(1, 2, 5, 32, requires_grad=True)
    refs = [torch.rand(2, 5, 4).clamp(0.1, 0.9),
            torch.rand(2, 5, 4).clamp(0.1, 0.9)]
    from mmengine.structures import InstanceData
    gt0 = InstanceData(bboxes=torch.tensor([[10., 10., 40., 40.]]), labels=torch.tensor([1]))
    gt1 = InstanceData(bboxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.long))
    metas = [{'img_shape': (64, 64)}, {'img_shape': (64, 64)}]
    valid = torch.tensor([[True, True, True, False, False],
                          [True, True, False, False, False]])
    losses = head.loss_refiner(hidden, refs, [gt0, gt1], metas, valid_masks=valid)
    assert set(losses.keys()) == {'refiner.loss_cls', 'refiner.loss_bbox', 'refiner.loss_iou'}
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(hidden.grad).all()

    head.set_text_embeddings(torch.randn(6, 16))
    assert head.num_classes == 6 and head.cls_out_channels == 6


def test_gzsd_summary_harmonic_mean():
    class_aps = {'a': 0.8, 'b': 0.6, 'n1': 0.5, 'n2': 0.3}
    summary = compute_gzsd_summary(class_aps, ['a', 'b'], ['n1', 'n2'])
    assert abs(summary['mAP50_base'] - 0.7) < 1e-6
    assert abs(summary['mAP50_novel'] - 0.4) < 1e-6
    expected_hm = 2 * 0.7 * 0.4 / (0.7 + 0.4)
    assert abs(summary['HM'] - expected_hm) < 1e-6
    assert abs(summary['novel/n1'] - 0.5) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_core_tensor_modules_cuda_backward():
    try:
        device = torch.device('cuda')
        dbr = RegionalBackgroundPrior(16, 4, num_levels=1).to(device)
        feature = torch.randn(1, 16, 7, 9, device=device, requires_grad=True)
        laqe = LanguageAwareQueryEnhancer(16, 12, 4, 32).to(device)
        visual = torch.randn(1, 5, 16, device=device, requires_grad=True)
        text = torch.randn(4, 12, device=device, requires_grad=True)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            prior, _ = dbr([feature])
            output = laqe(visual, text)
        assert torch.isfinite(prior).all() and torch.isfinite(output).all()
        (prior.mean() + output.mean()).backward()
        assert torch.isfinite(feature.grad).all() and torch.isfinite(visual.grad).all()
    except torch.cuda.OutOfMemoryError:
        pytest.skip('Shared GPU OOM during unit test')


def test_unseen_masked_focal_loss_zero_grad():
    from mmdet.models.losses import FocalLoss
    from soar.head import UnseenMaskedFocalLoss

    base = FocalLoss(use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=1.0)
    loss_fn = UnseenMaskedFocalLoss(base)
    assert loss_fn.use_sigmoid is True
    assert loss_fn.loss_weight == 1.0
    loss_fn.set_unseen_indices([0, 3])
    loss_fn.set_mask_unseen(True)

    torch.manual_seed(0)
    pred = torch.randn(10, 6, requires_grad=True)
    target = torch.tensor([1, 2, 4, 5, 6, 6, 6, 6, 6, 6], dtype=torch.long)
    w = torch.ones(10)
    loss_fn(pred, target, w).backward()
    assert float(pred.grad[:, [0, 3]].abs().max()) == 0.0
    assert float(pred.grad[:, [1, 2, 4, 5]].abs().max()) > 0.0

    # Also test weight=None
    pred2 = torch.randn(10, 6, requires_grad=True)
    loss_fn(pred2, target, None).backward()
    assert float(pred2.grad[:, [0, 3]].abs().max()) == 0.0
    assert float(pred2.grad[:, [1, 2, 4, 5]].abs().max()) > 0.0

    # Disabled -> unseen columns receive gradient
    loss_fn.set_mask_unseen(False)
    pred3 = torch.randn(10, 6, requires_grad=True)
    loss_fn(pred3, target, w).backward()
    assert float(pred3.grad[:, [0, 3]].abs().max()) > 0.0
