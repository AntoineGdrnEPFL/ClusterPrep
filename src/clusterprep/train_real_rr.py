"""Real RR/nRR baseline with a fixed outer test and grouped five-fold development."""
import argparse
from pathlib import Path
from .rr_simulated import read_json, write_json, digest, checksum
from .io import get_data_info_dict
from .labels import merge_cluster_labels, binary_subtype_target, labels_for
from .splits import split_data_keys


def load_settings(path):
    from .paths import resolve_path
    path=resolve_path(path); settings=read_json(path)
    from .paths import resolve_config
    return resolve_config(settings, config_path=path, relative="config")


def prepare(settings):
    seed=settings.get('seed',42); n_folds=settings.get('n_folds',5)
    source=merge_cluster_labels(get_data_info_dict(settings['data_dir']))
    samples={}; excluded={}; seen=set()
    for key,item in sorted(source.items()):
        target=binary_subtype_target(item,'rr_binary','ignore')
        if target is None:
            excluded[key]=sorted(labels_for(item));continue
        if item['cluster_id'] in seen:
            continue
        seen.add(item['cluster_id'])
        samples[key]={**item,'labels':sorted(labels_for(item)), 'rr_target':target,
            'chandra_path':None,'radio_full_field':True,'rr_study':settings['cnn_preprocessing']}
    development,_,test=split_data_keys(samples,seed=seed,test_size=settings.get('test_fraction',.2),
        use_val=False,task='rr_binary',candidate_policy='ignore')
    folds=[]
    for index in range(n_folds):
        train,_,validation=split_data_keys({k:samples[k] for k in development},seed=seed,
            n_folds=n_folds,fold_index=index,use_val=False,task='rr_binary',candidate_policy='ignore')
        fold=dict(fold=index,train=sorted(train),validation=sorted(validation),test=sorted(test))
        groups=[{samples[k]['cluster_id'] for k in fold[p]} for p in ('train','validation','test')]
        if any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError('Real cluster leakage')
        for p in ('train','validation','test'):
            if {samples[k]['rr_target'] for k in fold[p]} != {0,1}:
                raise ValueError(f'Both RR and nRR required in {p}')
        folds.append(fold)
    registry=dict(version=1,protocol='real_rr_nrr_only',seed=seed,n_folds=n_folds,
        test_fraction=settings.get('test_fraction',.2),samples=samples,folds=folds,excluded=excluded,
        preprocessing=settings['cnn_preprocessing'])
    registry['fingerprint']=digest(registry)
    root=Path(settings['split_dir'])
    if (root/'registry.json').exists():
        from .paths import relocate_tree
        old = read_json(root/'registry.json')
        old_body = {k:v for k,v in old.items() if k != 'fingerprint'}
        if digest(old_body) != old.get('fingerprint'):
            raise ValueError('Real registry fingerprint changed')
        new_body = {k:v for k,v in registry.items() if k != 'fingerprint'}
        if relocate_tree(old_body) != relocate_tree(new_body):
            raise ValueError('Existing artifact differs: frozen real registry inputs or settings')
        for fold in old['folds']:
            if read_json(root/f"fold_{fold['fold']}.json") != fold:
                raise ValueError('Frozen real fold differs from registry')
        return old
    write_json(root/'registry.json',registry,immutable=True)
    for fold in folds:write_json(root/f"fold_{fold['fold']}.json",fold,immutable=True)
    return registry


def saved_fold(split_config):
    """Read and validate the frozen registry referenced by a saved training run."""
    registry=read_json(split_config['real_registry'])
    if (digest({k:v for k,v in registry.items() if k!='fingerprint'}) != registry['fingerprint'] or
        registry['fingerprint'] != split_config['registry_fingerprint']):
        raise ValueError('Real registry fingerprint changed')
    fold=registry['folds'][split_config['fold_index']]
    if fold['fold'] != split_config['fold_index']:
        raise ValueError('Real registry fold mismatch')
    return registry,fold


def run(settings,prepare_only=False):
    registry=prepare(settings); index=settings['fold']; fold=registry['folds'][index]
    info=registry['samples']; partitions=('train','validation','test')
    if prepare_only:
        return {p:{'RR':sum(info[k]['rr_target'] for k in fold[p]),
                   'nRR':sum(1-info[k]['rr_target'] for k in fold[p])} for p in partitions}
    from .training import ExperimentConfig, run_experiment
    options=settings['training']
    if (options.get('model')!='dual_encoder_cnn' or options.get('modalities')!=['radio'] or
        options.get('mode')!='raw' or options.get('processed_dir') is not None or
        options.get('normalization') or options.get('normalization_bounds') or
        options.get('cross_validation') or options.get('transfer')):
        raise ValueError('Expected radio-only DualEncoderCNN with the shared study preprocessing and explicit folds')
    cfg=ExperimentConfig(**{**options,'task':'rr_binary','candidate_policy':'ignore','evaluate_test':False})
    return run_experiment(info,cfg,Path(settings['output_dir'])/f'fold_{index}'/'training',
        splits=[fold[p] for p in partitions],split_metadata=dict(protocol='real_rr_nrr_only',
            real_registry=str((Path(settings['split_dir'])/'registry.json').resolve()),
            registry_fingerprint=registry['fingerprint'],fold_index=index,n_folds=registry['n_folds']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only',action='store_true')
    modes.add_argument('--evaluate-real',metavar='RUN_DIRECTORY')
    parser.add_argument("--device")
    parser.add_argument("--evaluation-output")
    args=parser.parse_args()
    if args.evaluate_real:
        from .train_visible_rr import evaluate_real
        print(evaluate_real(args.evaluate_real, device=args.device or "cpu", output=args.evaluation_output))
    elif args.config:
        settings = load_settings(args.config)
        if args.device:
            settings["training"]["device"] = args.device
        print(run(settings,args.prepare_only))
    else:parser.error('--config or --evaluate-real required')


if __name__=='__main__':main()
