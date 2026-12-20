import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from thali.ct_dataset import split_crops
from thali.ct_recognition import ColourTextureEncoder, crop_transform
from thali.ct_vit import ColourTextureViT, GaborBank, colour_features
from train_ct_vit import contrastive_loss


def test_colour_primary_and_achromatic_values():
    rgb = torch.tensor([[[[1., 0., 0., .5]], [[0., 1., 0., .5]], [[0., 0., 1., .5]]]])
    actual = colour_features(rgb)[0, :, 0]
    expected = torch.tensor([[0., 3**.5/2, -3**.5/2, 0.],
                             [1., -.5, -.5, 0.], [1., 1., 1., 0.], [1., 1., 1., .5]])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_gabor_detects_texture_and_rejects_constant_interior():
    bank = GaborBank()
    assert bank.out_channels == 8
    constant = bank(torch.ones(1, 1, 40, 40))
    assert constant[:, :, 8:-8, 8:-8].max() < 1e-6
    stripes = torch.cos(torch.arange(40) * torch.pi / 2)[None, None, None, :].expand(1, 1, 40, 40)
    assert bank(stripes)[:, :, 8:-8, 8:-8].max() > 0.1


def test_checkpoint_roundtrip_and_training_gradients(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(4)
    config = {'backbone': 'vit_tiny_patch16_224', 'embed_dim': 16}
    model = ColourTextureViT(num_classes=2, pretrained=False, **config)
    image = Image.new('RGB', (37, 52), (190, 70, 20))
    batch = torch.stack([crop_transform()(image)] * 2)
    embeddings, logits = model(batch)
    loss = F.cross_entropy(logits, torch.tensor([0, 1])) + contrastive_loss(embeddings, torch.tensor([0, 0]))
    loss.backward()
    assert model.proj.weight.grad is not None
    assert torch.isfinite(model.backbone.patch_embed.proj.weight.grad).all()
    assert model.backbone.patch_embed.proj.weight.shape[1] == 15
    model.eval()
    with torch.inference_mode():
        expected, expected_logits = model(batch[:1])
    path = tmp_path / 'model.pt'
    torch.save({'format_version': 1, 'model_config': config, 'labels': ['rice', 'dal'],
                'state_dict': model.state_dict()}, path)
    encoder = ColourTextureEncoder(path, 'cpu')
    actual, predictions = encoder.encode_and_predict([image])
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6)
    assert predictions[0][0] == encoder.labels[expected_logits.argmax(1).item()]
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-6)
    empty, predictions = encoder.encode_and_predict([])
    assert empty.shape == (0, 16) and predictions == []


def test_contrastive_loss_rewards_matching_pairs():
    labels = torch.tensor([0, 1, 0, 1])
    aligned = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]], requires_grad=True)
    shuffled = aligned[[0, 1, 3, 2]]
    assert contrastive_loss(aligned, labels) < contrastive_loss(shuffled, labels)
    contrastive_loss(aligned, labels).backward()
    assert torch.isfinite(aligned.grad).all()


def test_split_keeps_views_together_and_rejects_reserved_plates(tmp_path):
    (tmp_path / 'rice').mkdir()
    rows = []
    for plate in range(5):
        for view in range(2):
            name = f'rice/{plate}_{view}.png'
            Image.new('RGB', (4, 4)).save(tmp_path / name)
            rows.append(dict(file=name, dish='rice', plate_id=str(plate)))
    (tmp_path / 'manifest.json').write_text(json.dumps(rows))
    train, val, labels = split_crops(tmp_path)
    assert labels == ['rice']
    assert not {row['plate_id'] for row in train} & {row['plate_id'] for row in val}
    assert len(train) + len(val) == len(rows)
    with pytest.raises(ValueError, match='reserved evaluation'):
        split_crops(tmp_path, excluded=['0'])


def test_pipeline_uses_ct_predictions_and_handles_no_segments():
    from thali.pipeline import ThaliPipeline
    pipeline = ThaliPipeline.__new__(ThaliPipeline)
    segment = SimpleNamespace(crop=lambda image: image, box=[0, 0, 5, 5], mask=np.ones((5, 5), dtype=bool))
    pipeline.segmenter = lambda image: ([segment], None)
    pipeline.classifier_mode = 'ct_vit'
    pipeline.knn = pipeline.linear_classifier = None
    pipeline.encoder = SimpleNamespace(encode_and_predict=lambda crops: (np.ones((1, 16)), [('rice', .8)]))
    pipeline.weigher = lambda *args: 100.
    from thali.estimation import NUTRIENTS
    pipeline.dishes = SimpleNamespace(nutrition=lambda *args: {name: 0 for name in NUTRIENTS},
                                     describe=lambda *args: {'status': 'reference_estimate'})
    result = pipeline.run(Image.new('RGB', (5, 5)))
    assert result['items'][0]['dish'] == 'rice'
    assert result['items'][0]['label_source'] == 'ct_vit'
    pipeline.segmenter = lambda image: ([], None)
    assert pipeline.run(Image.new('RGB', (5, 5)))['items'] == []


def test_evaluation_rejects_training_and_selection_leakage(tmp_path):
    from evaluate_pipeline import recognition_provenance
    checkpoint = tmp_path / 'best.pt'
    torch.save({'provenance': {'train_plate_ids': ['train'], 'val_plate_ids': ['val']}}, checkpoint)
    cfg = {'classifier': {'mode': 'ct_vit', 'checkpoint': 'best.pt'}}
    for plate in ['train', 'val']:
        with pytest.raises(ValueError, match='training or validation'):
            recognition_provenance(cfg, tmp_path, [plate])
    assert recognition_provenance(cfg, tmp_path, ['test'])['checkpoint_sha256']


def test_ct_pipeline_constructor_never_loads_dinov2(tmp_path, monkeypatch):
    import thali.pipeline as module
    sentinel = object()
    monkeypatch.setattr('thali.ct_recognition.ColourTextureEncoder', lambda *args: sentinel)
    monkeypatch.setattr(module, 'FeatureEncoder', lambda *args: pytest.fail('DINOv2 must not load'))
    monkeypatch.setattr(module, 'GroundedSAM2', lambda *args: None)
    monkeypatch.setattr(module, 'DishTable', lambda *args: None)
    monkeypatch.setattr(module, 'build_weight_estimator', lambda *args, **kwargs: None)
    cfg = {'device': 'cpu', 'classifier': {'mode': 'ct_vit', 'checkpoint': 'best.pt'},
           'segmentation': {}, 'dish_table': 'dishes.csv', 'weight': {}}
    pipeline = module.ThaliPipeline(cfg, tmp_path)
    assert pipeline.encoder is sentinel
    assert pipeline.knn is None and pipeline.linear_classifier is None


def test_missing_checkpoint_has_actionable_error(tmp_path):
    with pytest.raises(ValueError, match='Run train_ct_vit.py'):
        ColourTextureEncoder(tmp_path / 'missing.pt', 'cpu')
