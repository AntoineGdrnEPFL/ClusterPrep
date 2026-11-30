"""Deterministic random HDF5 projections: weak RR positives, no simulated test."""
from pathlib import Path
import h5py
import numpy as np
from .rr_simulated import checksum, digest, write_json


def select(config, options, output):
    if set(options)-{'seed','halo_count','projections_per_halo','n_folds'}:
        raise ValueError('Unknown random selection option')
    seed=options.get('seed',42)
    count=options.get('halo_count',200)
    projections=options.get('projections_per_halo',1)
    n_folds=options.get('n_folds',5)
    if not isinstance(count,int) or count < 1 or projections not in (1,2,3) or n_folds < 2:
        raise ValueError('Invalid random selection size or fold count')
    candidates=[]; sources={}
    for snapshot in sorted(config['snapshots'],key=lambda s:s['id']):
        path=Path(snapshot['path']).resolve()
        sources[snapshot['id']]=dict(path=str(path),sha256=checksum(path),redshift=snapshot['redshift'])
        with h5py.File(path,'r') as handle:
            for halo in sorted(handle):
                if isinstance(handle[halo],h5py.Group) and 'maps' in handle[halo]:
                    if handle[halo]['maps'].ndim != 3 or handle[halo]['maps'].shape[0] != 3:
                        raise ValueError(f'Expected three maps: {path}/{halo}')
                    candidates.append((snapshot['id'],halo))
    if count > len(candidates):
        raise ValueError('Requested more halos than available snapshot/halo records')
    rng=np.random.default_rng(seed)
    chosen=sorted(rng.choice(len(candidates),size=count,replace=False).tolist())
    rows=[]
    for index in chosen:
        snapshot,halo=candidates[index];source=sources[snapshot]
        for axis in sorted(rng.choice(list('xyz'),size=projections,replace=False).tolist()):
            rows.append(dict(sample_id=f'{snapshot}_{halo}_{axis}',snapshot=snapshot,halo_id=halo,projection=axis,
                group_id=halo,label=1,annotation='Assumed RR positive',hdf5_path=source['path'],
                source_sha256=source['sha256'],redshift=source['redshift']))
    groups=sorted({r['group_id'] for r in rows})
    if len(groups)<n_folds:
        raise ValueError('Too few distinct halo groups for folds')
    blocks=np.array_split(rng.permutation(groups),n_folds)
    folds=[]
    for index,block in enumerate(blocks):
        validation=set(block.tolist());train=set(groups)-validation
        folds.append(dict(fold=index,groups=dict(train=sorted(train),validation=sorted(validation),test=[]),
            train=[r['sample_id'] for r in rows if r['group_id'] in train],
            validation=[r['sample_id'] for r in rows if r['group_id'] in validation],test=[]))
    registry=dict(version=1,selection='random_weak_positive',options=dict(seed=seed,halo_count=count,
        projections_per_halo=projections,n_folds=n_folds),sources=sources,samples=rows,folds=folds,
        group_policy='Same numerical halo ID grouped across snapshots; physical identities unverified')
    registry['fingerprint']=digest(registry)
    write_json(output,registry,immutable=True)
    return registry
