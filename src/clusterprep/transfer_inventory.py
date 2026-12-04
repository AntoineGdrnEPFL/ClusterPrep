"""Read-only, content-hashed scientific input closure. Never transfers or deletes.

Paths required by label discovery are retained even when their bytes duplicate.
The manifest distinguishes missing dependencies from intentionally regenerated
outputs. It is a conservative family-level closure, not a minimal per-batch list.
"""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
from .paths import project_root, resolve_config

FAMILIES = {
    'RAW': ['rr_rh_radio_5folds'],
    'T50kpcSUB': ['rr_rh_t50kpcsub_xray_dual_encoder_5folds'],
    'CHANDRA': ['de_nde_radio_xray_5folds'],
    'LEGACY': ['de_nde_radio_optical_5folds'],
    'Planck': ['de_nde_planck_5folds'],
    'real_rr': ['real_rr'],
    'simulated_rr': ['simulated_rr/base.json', 'simulated_rr/empirical.json', 'simulated_rr/extended_snr.json'],
    'visible_rr': ['simulated_rr/visible_dual_radio'],
    'random_rr': ['simulated_rr/random_dual_radio'],
    'hybrid_rr': ['simulated_rr/hybrid_dual_radio'],
    'transfer': ['transfer'],
    'historical': ['de_nde_raw_t50kpcsub_chandra_5folds', 'rr_rh_multimodal_5folds', 'zoom', 'radio_noise', 'zoom_multilabel', 'binary_subtypes_multimodal_5folds'],
    'matched': ['matched_historical'],
}
INPUT_KEYS = {'data_dir', 'raw_root', 'raw_path', 'chandra_path', 'legacy_path',
              'source_path', 'hdf5_path', 'split_dir', 'real_split_dir', 'visible_registry',
              'real_registry', 'base_config', 'source_experiment', 'checkpoint',
              'checkpoint_path', 'config_path', 'annotations_dir', 'catalog_path', 'catalogue_path'}
OUTPUT_KEYS = {'output_dir', 'processed_dir', 'scattering_dir', 'matched_cache_dir',
               'cache_dir', 'cache_root', 'log_dir', 'output_root'}
MODALITIES = {'RAW': 'RAW', 'T50kpcSUB': 'T50kpcSUB', 'CHANDRA': 'CHANDRA', 'LEGACY': '_legacy'}


def checksum(path):
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError(f'Input changed during hashing: {path}')
    return h.hexdigest()


class Inventory:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}
        self.missing = []
        self.regenerable = []
        self.seen = set()
        self.products = set()
        self.family_products = {}

    def add(self, path, family, role, required=True):
        p = Path(path)
        p = p if p.is_absolute() else self.root / p
        # Keep lexical paths: symlink aliases and class folders carry meaning.
        p = Path(os.path.abspath(p))
        if '\n' in str(p) or '\r' in str(p) or '\\' in str(p):
            raise ValueError(f'Unsupported manifest filename: {p}')
        if not p.exists():
            if required:
                record = {'path': str(p), 'family': family, 'role': role}
                if record not in self.missing:
                    self.missing.append(record)
            return
        if p.is_dir():
            for item in sorted(p.rglob('*')):
                if item.is_file() and item.name != '.DS_Store' and not any(v in item.parts for v in ('__pycache__', '.pytest_cache')):
                    self.add(item, family, role)
            return
        entry = self.files.setdefault(str(p), {'source': str(p), 'families': set(), 'roles': set()})
        entry['families'].add(family)
        entry['roles'].add(role)
        if p.suffix.lower() in {'.json', '.csv'}:
            token = (str(p), family)
            if token not in self.seen:
                self.seen.add(token)
                self.inspect(p, family, role)

        if p.suffix.lower() in {'.pt', '.pth', '.ckpt'} and role == 'selected pretrained checkpoint':
            token = (str(p), family)
            if token not in self.seen:
                self.seen.add(token)
                import torch
                payload = torch.load(p, map_location='cpu', weights_only=True)
                if isinstance(payload, dict):
                    metadata = {k:payload[k] for k in ('config','split_provenance','cross_validation') if k in payload}
                    self.inspect(p, family, role, metadata)

    def original_data(self, directory, family, products):
        base = Path(directory)
        for product in products | {'RAW'}:
            if product in MODALITIES:
                self.add(base / MODALITIES[product], family, 'observation and folder-derived labels')
            elif product != 'Planck':
                self.add(base / product, family, 'selected radio product')
        self.add(base.parent / 'cluster_source_data.csv', family, 'classification catalogue', required=base.name == 'classified')

    def checkpoint_source(self, path, family):
        p = Path(path)
        if p.suffix in {'.pt', '.pth', '.ckpt'}:
            self.add(p, family, 'selected pretrained checkpoint')
            base = p.parent
        else:
            base = p
            self.add(base/'best.pt', family, 'selected pretrained checkpoint')
        for name in ('config.json', 'splits.json'):
            self.add(base/name, family, 'checkpoint provenance and ancestor exposure')
        for name in ('transfer.json', 'transfer_splits_report.json', 'normalization.json', 'thresholds.json', 'environment.json'):
            self.add(base/name, family, 'checkpoint provenance and ancestor exposure', required=False)

    def inspect(self, p, family, role, data=None):
        if p.suffix.lower() == '.csv':
            # Annotation exports have HDF5 paths, never image-derived labels.
            try:
                with p.open(newline='') as f:
                    for row in csv.DictReader(f):
                        for key in ('hdf5_path', 'path'):
                            value = row.get(key)
                            if value and Path(value).suffix.lower() in {'.h5', '.hdf5'}:
                                self.add(value, family, 'annotation source HDF5')
            except (UnicodeError, csv.Error) as exc:
                self.missing.append({'path': str(p), 'family': family, 'role': f'unreadable CSV: {exc}'})
            return
        if data is None:
            try:
                data = json.loads(p.read_text())
            except (ValueError, UnicodeError) as exc:
                self.missing.append({'path': str(p), 'family': family, 'role': f'invalid metadata: {exc}'})
                return
        is_config = 'configs' in p.parts
        rr = is_config and any(v in p.parts for v in ('real_rr', 'simulated_rr'))
        base = p.parent if rr else self.root
        products = set(self.products) | self.family_products.get(family, set()) | {'RAW'}
        def infer(node):
            if isinstance(node, dict):
                if node.get('radio_source'):
                    products.add(node['radio_source'])
                for mod in node.get('modalities') or []:
                    products.add({'radio':'RAW','xray':'CHANDRA','legacy':'LEGACY','planck':'Planck'}[mod])
                if node.get('mode') in ('pair', 'multimodal') and node.get('modalities') is None:
                    products.add('CHANDRA')
                if node.get('radio_preprocessing') == 'matched_resolution':
                    products.update({'RAW', 'T50kpcSUB'})
                for v in node.values():infer(v)
            elif isinstance(node, list):
                for v in node:infer(v)
        infer(data)
        self.family_products.setdefault(family, set()).update(products)
        def path(value, relative_base=base):
            q = Path(value)
            return q if q.is_absolute() else Path(os.path.abspath(relative_base/q))
        def walk(node, parent=''):
            if isinstance(node, list):
                for v in node:walk(v, parent)
            if not isinstance(node, dict):return
            for key, value in node.items():
                if Path(str(key)).is_absolute() and Path(str(key)).suffix.lower() in {'.fits','.csv','.hdf5','.h5','.pt','.pth'}:
                    self.add(key, family, 'provenance source')
                if isinstance(value, str):
                    if parent == 'radio_paths' and key not in products:
                        continue
                    if key in OUTPUT_KEYS:
                        self.regenerable.append({'path':str(path(value)), 'family':family, 'role':key})
                    elif key == 'raw_root':
                        directory = path(value)
                        pattern = re.sub(r'\{[^}]+\}', '*', node.get('filename_pattern', '{cluster_id}_legacy.fits'))
                        if not directory.is_dir():
                            self.add(directory, family, 'optical discovery root')
                        else:
                            for optical in sorted(directory.rglob(pattern)):
                                self.add(optical, family, 'optical observation')
                    elif key == 'data_dir':
                        self.original_data(path(value), family, products)
                    elif key in {'source_experiment','checkpoint','checkpoint_path'}:
                        self.checkpoint_source(path(value), family)
                    elif key == 'source' and parent == 'matched_cohort':
                        self.add(path(value,p.parent), family, 'frozen matched cohort')
                        self.add(self.root/'outputs/common_wcs_validation/inputs/lofar_psz2_catalog.fits',family,'physical catalogue')
                    elif key in INPUT_KEYS:
                        self.add(path(value), family, key)
                    elif key == 'path' and Path(value).suffix.lower() in {'.h5','.hdf5','.fits','.pt','.pth','.json'}:
                        if Path(value).suffix in {'.pt','.pth'}:
                            self.checkpoint_source(path(value),family)
                        else:self.add(path(value),family,'referenced input')
                    elif parent in {'radio_paths','relic_masks'}:
                        self.add(path(value),family,parent)
                    elif Path(value).is_absolute() and Path(value).suffix.lower() in {'.fits','.hdf5','.h5','.csv','.pt','.pth'}:
                        # Fail closed on previously unseen input reference schemas.
                        self.add(value,family,f'additional metadata reference: {key}')
                elif isinstance(value,(dict,list)):walk(value,key)
        walk(data)

    def family(self, name, modalities=()):
        self.products = set(modalities)
        for rel in FAMILIES[name]:
            self.add(self.root/'clusterprep/configs'/rel, name, 'experiment definition/frozen metadata')
        if name in {'visible_rr','random_rr','hybrid_rr'}:
            self.add(self.root/'clusterprep/configs/simulated_rr/visibility.json',name,'simulation physical definition')
        if name in {'visible_rr', 'hybrid_rr'}:
            self.add(self.root/'clusterprep/data/simulated_rr/visible_splits',name,'frozen human-selected projection splits')
            annotations = sorted((self.root/'candidate_RR_simulated').glob('*.csv'))
            if not annotations:
                self.add(self.root/'candidate_RR_simulated/required-annotation-exports.csv',name,'missing original human annotations')
            for p in annotations:
                self.add(p,name,'original human annotations')
        if name == 'Planck' or 'Planck' in modalities:
            self.add(self.root/'planck_PR4_data/PR4_NILC_y_map.fits',name,'Planck y map')
        if name == 'real_rr':
            self.add(self.root/'clusterprep/data/real_rr',name,'frozen real RR splits')
        if name == 'simulated_rr':
            self.add(self.root/'clusterprep/data/simulated_rr/splits',name,'frozen real/halo splits')

    def records(self):
        result = []
        for source, entry in sorted(self.files.items()):
            p = Path(source)
            try: relative = str(p.relative_to(self.root))
            except ValueError:
                # External inputs have explicit isolated destinations; no ../ escapes.
                relative = 'external/' + str(p).lstrip('/')
            labels = []
            if 'classified' in p.parts:
                i = p.parts.index('classified')
                if len(p.parts)>i+3:labels=[p.parts[i+2]]
            result.append({**entry, 'relative_path':relative, 'bytes':p.stat().st_size,
                           'sha256':checksum(p), 'families':sorted(entry['families']),
                           'roles':sorted(entry['roles']), 'folder_labels':labels,
                           'symlink_target':str(p.resolve()) if p.is_symlink() else None})
        return result


def write_inventory(output, root, records, missing, regenerable, target_root=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    for r in records:groups.setdefault(r['sha256'],[]).append(r['relative_path'])
    families = sorted({f for r in records for f in r['families']} | {m['family'] for m in missing})
    totals = {}
    for family in families:
        selected = [r for r in records if family in r['families']]
        unique = {r['sha256']:r['bytes'] for r in selected}
        totals[family] = dict(files=len(selected),bytes=sum(r['bytes'] for r in selected),
                              unique_content_bytes=sum(unique.values()),
                              missing=sum(m['family']==family for m in missing))
    manifest = dict(version=1, source_root=str(root), files=records,
                    bytes=sum(r['bytes'] for r in records),
                    unique_content_bytes=sum({r['sha256']:r['bytes'] for r in records}.values()),
                    family_totals=totals, complete=not missing,
                    duplicate_content={k:v for k,v in groups.items() if len(v)>1},
                    policy='Path-complete conservative family closure; no cache inclusion; no deduplication of required paths')
    def dump(name,value):(output/name).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    dump('transfer_manifest.json',manifest)
    dump('missing_dependencies.json',missing)
    dump('regenerable_dependencies.json',regenerable)
    # rsync source is / so dependencies outside the workspace are supported.
    (output/'transfer_files.txt').write_text(''.join(r['source'].lstrip('/')+'\n' for r in records))
    (output/'transfer_checksums.sha256').write_text(''.join(r['sha256']+'  '+r['source'].lstrip('/')+'\n' for r in records))
    with (output/'transfer_sizes.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['path','bytes','sha256','families','folder_labels'])
        writer.writerows((r['relative_path'],r['bytes'],r['sha256'],';'.join(r['families']),';'.join(r['folder_labels'])) for r in records)
    # Mirror source paths under a chosen destination; this supports rsync --files-from /.
    relocation = dict(version=1, source_root=str(root), target_root=target_root,
        destination_layout='Mirror absolute source paths below DEST; set project_root=DEST + source_root',
        relocations=[dict(source=str(root),target=str(Path(target_root)/str(root).lstrip('/')) if target_root else None)],
        files=[dict(source=r['source'],destination_suffix=r['source'].lstrip('/')) for r in records])
    for r in records:
        if not Path(r['source']).is_relative_to(root):
            relocation['relocations'].append(dict(source=r['source'],target=str(Path(target_root)/r['source'].lstrip('/')) if target_root else None))
    dump('path_relocation.json',relocation)
    # Fixed dry-run mode: never a live transfer, even if called accidentally.
    (output/'rsync_dry_run.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
: "${TRANSFER_HOST:?Set the approved transfer endpoint}" "${DEST:?Set destination mirror root}"
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec rsync -anL --relative --files-from="$HERE/transfer_files.txt" --itemize-changes / "$TRANSFER_HOST:$DEST/"
''')
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path)
    parser.add_argument('--family',action='append',choices=sorted(FAMILIES))
    parser.add_argument('--modality',action='append',choices=[*MODALITIES,'Planck'],default=[])
    parser.add_argument('--config',action='append',type=Path,default=[])
    parser.add_argument('--complete',action='store_true',help='All supported scientific families; includes all config JSONs')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--target-root',help='Optional verified remote mirror root; no remote access')
    args=parser.parse_args(argv)
    root=(args.project_root or project_root()).resolve();inv=Inventory(root)
    families=sorted(FAMILIES) if args.complete else args.family or []
    if not families and not args.config:parser.error('Select --family, --complete or --config')
    for family in families:inv.family(family,args.modality)
    if args.complete:
        inv.products=set(args.modality)
        for p in sorted((root/'clusterprep/configs').rglob('*.json')):inv.add(p,'complete_extra','experiment definition/frozen metadata')
        inv.add(root/'configs','complete_extra','external experiment definitions')
    for p in args.config:inv.add(p.resolve(),'custom','experiment definition')
    records=inv.records()
    result=write_inventory(args.output,root,records,inv.missing,inv.regenerable,args.target_root)
    print(json.dumps({k:result[k] for k in ('bytes','unique_content_bytes','complete','family_totals')},indent=2))
    if inv.missing:
        print(f'{len(inv.missing)} unresolved input dependencies; see missing_dependencies.json')
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
