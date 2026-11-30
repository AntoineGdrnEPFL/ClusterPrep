"""Prepare immutable real outer/CV and grouped simulation splits before synthesis."""
import argparse
import warnings
import h5py
from .io import get_data_info_dict
from .labels import merge_cluster_labels, labels_for
from .splits import split_data_keys
from .rr_simulated import VERSION, load_config, write_json, checksum, audit_fold


def prepare(config):
    info = merge_cluster_labels(get_data_info_dict(config['data_dir']))
    real, negatives, positives, excluded = {}, {}, [], {}
    seen = set()
    for key in sorted(info):
        item = info[key]
        if item['cluster_id'] in seen:
            continue
        seen.add(item['cluster_id'])
        labels = labels_for(item)
        # Unknown, candidate and DE-only annotations are not verified negatives.
        if not labels or labels - {'DE', 'NDE', 'RR', 'RH'} or not labels & {'RR', 'RH', 'NDE'}:
            excluded[key] = sorted(labels)
            continue
        item = {**item, 'labels': sorted(labels), 'rr_target': int('RR' in labels)}
        real[key] = item
        if item['rr_target']:
            positives.append(key)
        else:
            # All members are known nRR; one stratum avoids incidental RH balancing.
            negatives[key] = {**item, 'labels': ['NDE']}
    if not positives:
        raise ValueError('At least one confirmed real RR is required for final evaluation')
    train, _, test = split_data_keys(negatives, seed=config['seed'], use_val=False,
                                   task='rr_binary', candidate_policy='ignore')
    halos = []
    linked = config.get('halo_identity', 'snapshot_local')
    if linked not in {'snapshot_local', 'shared_halo_id', 'mapping'}:
        raise ValueError('halo_identity: snapshot_local, shared_halo_id or mapping')
    if linked == 'snapshot_local' and len(config['snapshots']) > 1:
        warnings.warn('Cross-snapshot halo correspondence unknown; configure a verified mapping before claiming independence.')
    for snapshot in config['snapshots']:
        source_hash = checksum(snapshot['path'])
        with h5py.File(snapshot['path'], 'r') as file:
            for halo in sorted(file):
                if not isinstance(file[halo], h5py.Group) or 'maps' not in file[halo]:
                    continue
                identity = f"{snapshot['id']}/{halo}"
                group = (halo if linked == 'shared_halo_id' else
                         config['halo_groups'][identity] if linked == 'mapping' else identity)
                halos.append(dict(snapshot=snapshot['id'], halo_id=halo, group_id=group,
                                  source_sha256=source_hash))
    groups = {h['group_id']: dict(cluster_id=h['group_id'], labels=['NDE']) for h in halos}
    outer = dict(version=VERSION, seed=config['seed'], n_folds=config['n_folds'],
                 train=sorted(train), test=sorted(test + positives), nrr_test=sorted(test),
                 confirmed_rr=positives, real_samples=real, excluded=excluded,
                 halos=halos, halo_identity=linked, snapshots=config['snapshots'])
    folds = []
    for index in range(config['n_folds']):
        kwargs = dict(seed=config['seed'], n_folds=config['n_folds'], fold_index=index,
                      use_val=False, task='rr_binary', candidate_policy='ignore')
        tr, _, va = split_data_keys({k: negatives[k] for k in train}, **kwargs)
        ht, _, hv = split_data_keys(groups, **kwargs)
        fold = dict(version=VERSION, fold=index, train=sorted(tr), validation=sorted(va),
                    test=outer['test'], reference_pool=sorted(tr), halo_train=sorted(ht), halo_validation=sorted(hv))
        audit_fold(outer, fold)
        folds.append(fold)
    write_json(f"{config['split_dir']}/outer_split.json", outer, immutable=True)
    for fold in folds:
        write_json(f"{config['split_dir']}/fold_{fold['fold']}.json", fold, immutable=True)
    return outer, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    prepare(load_config(args.config))


if __name__ == '__main__':
    main()
