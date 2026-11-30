from pathlib import Path
import h5py
import pytest
from clusterprep.rr_visibility import write_csv
from clusterprep.rr_visibility_all import merge_annotations, discover, import_review


def test_merge_latest_and_conflicting_decisions(tmp_path):
    a, b = tmp_path/'annotations.csv', tmp_path/'annotations2.csv'
    row = dict(sample_id='S099_Halo001_x', annotation='Visible RR', comment='', updated_at='2026-01-01T00:00:00+00:00')
    write_csv(a, [row])
    write_csv(b, [dict(row, annotation='Not visible', updated_at='2026-01-02T00:00:00+00:00')])
    assert merge_annotations([a,b])[row['sample_id']]['annotation'] == 'Not visible'
    write_csv(b, [dict(row, annotation='Not visible')])
    with pytest.raises(ValueError, match='Conflicting'):
        merge_annotations([a,b])


def test_discovery_keeps_every_halo_without_loading_maps(tmp_path):
    with h5py.File(tmp_path/'RadioMaps_S099.hdf5', 'w') as f:
        f.create_group('Halo001')
        f.create_group('Halo002')
    selected, _, excluded = discover(tmp_path, {'snapshots':[{'id':'S099','redshift':.1}]})
    assert len(selected) == 2
    assert not excluded  # A malformed projection will fail individually during processing.
    assert selected[0]['group_id'] == 'S099/Halo001'


def test_annotated_projection_without_record_is_preserved(tmp_path):
    write_csv(tmp_path/'annotations.csv', [dict(sample_id='S099_Halo001_x', annotation='Marginal RR', comment='', updated_at='')])
    decisions, imported = import_review(tmp_path, tmp_path/'output')
    assert 'S099_Halo001_x' in decisions
    assert 'S099_Halo001_y' not in decisions
    assert imported == {}
