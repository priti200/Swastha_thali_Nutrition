import json
from types import SimpleNamespace

import pytest
from PIL import Image

import build_prototypes
from make_crops_from_masks import diverse_order


def test_diverse_sampling_visits_plates_before_repeated_views():
    samples = [SimpleNamespace(plate_id=plate, stamp=f'{plate}-{view}')
               for plate, count in [('a', 4), ('b', 2), ('c', 3)]
               for view in range(count)]
    ordered = diverse_order(samples)
    assert {s.plate_id for s in ordered[:3]} == {'a', 'b', 'c'}
    assert {s.plate_id for s in ordered[3:6]} == {'a', 'b', 'c'}
    assert sorted(s.stamp for s in ordered) == sorted(s.stamp for s in samples)
    assert [s.stamp for s in diverse_order(samples)] == [s.stamp for s in ordered]


def test_untracked_crop_is_rejected_before_model_loading_or_writing(tmp_path, monkeypatch):
    source = tmp_path / 'crops'
    (source / 'rice').mkdir(parents=True)
    Image.new('RGB', (8, 8)).save(source / 'rice' / 'untracked.png')
    (source / 'manifest.json').write_text(json.dumps([]))
    out = tmp_path / 'prototypes.npz'
    monkeypatch.setattr('sys.argv', ['build_prototypes.py', '--src', str(source), '--out', str(out)])
    def unexpected_model(*args, **kwargs):
        pytest.fail('Must reject invalid provenance before loading a model')
    monkeypatch.setattr(build_prototypes, 'FeatureEncoder', unexpected_model)
    with pytest.raises(ValueError, match='missing from its provenance manifest'):
        build_prototypes.main()
    assert not out.exists()
