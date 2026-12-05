"""Migration utilities: explicit commands, validation and tiny FP32 smoke tests.

No command transfers data. Phase 4 launch previews by default; --submit explicitly submits.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import sys
from .paths import resolve_config, resolve_path, project_root


def schema(spec):
    if isinstance(spec.get('experiments'), list):return 'suite'
    if 'base_config' in spec:return 'visible_rr'
    if 'snapshots' in spec:return 'simulated_rr'
    if 'data_dir' in spec and 'training' in spec:return 'real_rr'
    raise ValueError('Unknown configuration schema; select an existing supported experiment config')


def resolved_config(path, device=None):
    path=Path(path).resolve()
    original=json.loads(path.read_text());kind=schema(original)
    spec=resolve_config(original,config_path=path,relative='project' if kind=='suite' else 'config')
    options=spec['experiments'] if kind=='suite' else [spec['training']]
    for option in options:
        # Eager FP32 is an explicit migration execution setting, not a new algorithm.
        option['use_compile']=False
        if device is not None:option['device']=device
        for key in ('amp','use_amp','tf32','distributed'):
            if option.get(key):raise ValueError(f'Migration baseline does not support {key}')
        if option.get('processed_dir') is None and 'processed_dir' not in option:
            option['processed_dir']=str(resolve_path('processed', role='processed'))
    return spec,kind


def training_command(config, *, python=sys.executable, device=None, fold=None, independent=False):
    path=Path(config).resolve();spec=json.loads(path.read_text());kind=schema(spec)
    options=spec['experiments'] if kind=='suite' else [spec['training']]
    if independent and any(o.get('cross_validation') and o['cross_validation'].get('enabled',True) for o in options):
        raise ValueError('Internal CV is not an independent fold job: run once or implement plan/fold/aggregate/refit stages')
    if any(o.get('use_compile','auto') is not False for o in options):
        raise ValueError('Use resolve-config first: migration launch requires explicit use_compile=false')
    command=[str(python),'-u','-m']
    if kind=='suite':command+=['clusterprep',str(path)]
    else:command+=['clusterprep.train_'+kind,'--config',str(path)]
    # visible_rr covers the shared visible/random/hybrid schema.
    if kind=='simulated_rr':
        if fold is None:raise ValueError('Simulated RR config requires an explicit --fold')
        command+=['--fold',str(fold)]
    if device is not None:command+=['--device',device]
    return command


def environment(device='auto'):
    from .devices import resolve_device
    import torch
    resolved=resolve_device(device)
    result=dict(python=platform.python_version(),platform=platform.platform(),architecture=platform.machine(),
                device=str(resolved),cuda_available=torch.cuda.is_available(),torch_cuda=torch.version.cuda,
                cuda_validated=False,packages={n:importlib.metadata.version(n) for n in
                    ('torch','torchvision','numpy','scipy','astropy','reproject','scikit-learn')})
    if sys.version_info<(3,12):raise ValueError('Migration baseline requires Python 3.12 or newer')
    if resolved.type=='cuda':result['gpu']=torch.cuda.get_device_name(resolved)
    return result


def smoke(device='cpu'):
    """One tiny forward/backward + CPU checkpoint reload, no production data."""
    import io
    import torch
    from .devices import resolve_device
    from .models import SimpleCNN
    selected=resolve_device(device)
    torch.manual_seed(42)
    model=SimpleCNN(num_classes=2).to(selected)
    x=torch.linspace(0,1,2*32*32,dtype=torch.float32).reshape(2,1,32,32).to(selected)
    y=torch.tensor([0,1],device=selected)
    logits=model(x);loss=torch.nn.functional.cross_entropy(logits,y);loss.backward()
    if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise ValueError('Non-finite FP32 smoke result')
    buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
    restored=SimpleCNN(num_classes=2)
    restored.load_state_dict(torch.load(buffer,map_location='cpu',weights_only=True))
    model.eval();restored.eval()
    with torch.no_grad():torch.testing.assert_close(model(x).cpu(),restored(x.cpu()),rtol=1e-4,atol=1e-5)
    return dict(device=str(selected),loss=float(loss.detach().cpu()),checkpoint_cpu_reload=True,
                cuda_validated=selected.type=='cuda',production_training=False)


def validate_inputs(manifest_path, mirror_root=None):
    from .transfer_inventory import checksum
    manifest=json.loads(Path(manifest_path).read_text())
    if not manifest.get('complete'):raise ValueError('Inventory contains missing dependencies; resolve them before execution')
    failures=[]
    for item in manifest['files']:
        path=(Path(mirror_root)/item['source'].lstrip('/')) if mirror_root else resolve_path(item['source'])
        if not path.is_file() or path.stat().st_size!=item['bytes']:
            failures.append(dict(path=str(path),reason='missing or changed size'));continue
        if checksum(path)!=item['sha256']:failures.append(dict(path=str(path),reason='SHA256 mismatch'))
    if failures:raise ValueError(json.dumps(failures,indent=2))
    return dict(files=len(manifest['files']),bytes=manifest['bytes'],verified=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'benchmark':
        from .benchmark import main as benchmark_main
        return benchmark_main(argv[1:])
    if argv and argv[0] in {'launch', 'campaign', 'worker'}:
        from .hpc_campaign import main as campaign_main
        return campaign_main(argv)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action in ('validate-env','smoke'):
        q=sub.add_parser(action);q.add_argument('--device',default='cpu')
    q=sub.add_parser('resolve-config');q.add_argument('config',type=Path);q.add_argument('--output',required=True,type=Path);q.add_argument('--device')
    q=sub.add_parser('validate-inputs');q.add_argument('manifest',type=Path);q.add_argument('--mirror-root',type=Path)
    for action in ('command','run'):
        q=sub.add_parser(action);q.add_argument('config',type=Path);q.add_argument('--device');q.add_argument('--fold',type=int);q.add_argument('--independent',action='store_true')
    args=p.parse_args(argv)
    if args.action in ('validate-env','smoke'):
        result=environment(args.device) if args.action=='validate-env' else smoke(args.device)
    elif args.action=='resolve-config':
        spec,kind=resolved_config(args.config,args.device)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(spec,f,indent=2);f.write('\n')
        provenance=dict(source=str(args.config.resolve()),source_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                        schema=kind,execution_changes=['path resolution','use_compile=false']+(['device override'] if args.device else []))
        with args.output.with_suffix(args.output.suffix+'.provenance.json').open('x') as f:json.dump(provenance,f,indent=2)
        result=dict(config=str(args.output.resolve()),**provenance)
    elif args.action=='validate-inputs':result=validate_inputs(args.manifest,args.mirror_root)
    else:
        command=training_command(args.config,device=args.device,fold=args.fold,independent=args.independent)
        if args.action=='run':
            # Explicit execution entry, never used by the inventory or command preview.
            os.execv(sys.executable,command)
        result=dict(argv=command,shell=shlex.join(command))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
