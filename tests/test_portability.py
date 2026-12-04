"""Migration invariants: no production inputs, training campaigns or remote calls."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from clusterprep.devices import resolve_device
from clusterprep.paths import resolve_path, resolve_config, relocate_tree, project_root
from clusterprep.hpc import training_command, resolved_config, smoke, validate_inputs
from clusterprep.transfer_inventory import Inventory, write_inventory
from clusterprep.dataset import ClusterDataset
from test_matched_dataset import catalog


@pytest.mark.parametrize('cuda,mps,expected',[(True,True,'cuda'),(False,True,'mps'),(False,False,'cpu')])
def test_device_auto_order(cuda,mps,expected):
    with patch('torch.cuda.is_available',return_value=cuda), patch('torch.cuda.device_count',return_value=2), patch('torch.cuda.current_device',return_value=0), patch('torch.backends.mps.is_available',return_value=mps):
        assert str(resolve_device())==expected
        assert str(resolve_device('cpu'))=='cpu'
        if cuda:assert str(resolve_device('cuda:1'))=='cuda:1'
        with pytest.raises(ValueError):resolve_device('cuda:2')


@pytest.mark.parametrize('name',['mps','cuda','cuda:0','cuda:-1','cpu:0','gpu','xpu'])
def test_explicit_unavailable_or_invalid(name):
    with patch('torch.cuda.is_available',return_value=False),patch('torch.backends.mps.is_available',return_value=False):
        with pytest.raises(ValueError):resolve_device(name)


def relocation(monkeypatch,tmp_path,source,target):
    profile=tmp_path/'paths.json'
    profile.write_text(json.dumps(dict(version=1,project_root=str(target),roots={'datasets':str(target)},
        relocations=[dict(source=str(source),target=str(target))])))
    monkeypatch.setenv('CLUSTERPREP_PATHS',str(profile))
    monkeypatch.delenv('CLUSTERPREP_PROJECT_ROOT',raising=False)
    return profile


def test_prefix_boundaries_and_config_relatives(tmp_path,monkeypatch):
    source=tmp_path/'old';target=tmp_path/'new';target.mkdir()
    relocation(monkeypatch,tmp_path,source,target)
    assert resolve_path(source/'x.fits')==target/'x.fits'
    assert resolve_path(tmp_path/'old-other/x.fits')==tmp_path/'old-other/x.fits'
    assert resolve_path('datasets://x.fits')==target/'x.fits'
    with pytest.raises(ValueError):resolve_path('datasets://../escape')
    spec={'data_dir':'observations','seed':42,'split':{'fold_index':3},'training':{'batch_size':16}}
    before=deepcopy(spec);config=target/'configs/real/fold_3.json'
    actual=resolve_config(spec,config_path=config,relative='config')
    assert actual['data_dir']==str(config.parent/'observations')
    assert spec==before and actual['split']==spec['split']
    assert resolve_config(spec,config_path=config)['data_dir']==str(target/'observations')


@pytest.mark.parametrize('mode,expected',[('pair',1),('multimodal',2)])
@pytest.mark.parametrize('preprocessing',['historical','matched_resolution'])
def test_relocated_science_and_eligibility(catalog,tmp_path,monkeypatch,mode,expected,preprocessing):
    original,cid,cache=catalog
    info=deepcopy(original);absent=deepcopy(info[cid]);absent['cluster_id']='absent';absent['chandra_path']=None
    absent['physical_record']['cluster_id']='absent';info['absent']=absent
    options=dict(mode=mode,modalities=['radio','xray'],task='rr_rh',size=128,
        processed_dir=None,radio_preprocessing=preprocessing,missing_modality_policy='optional')
    before=ClusterDataset(info,list(info),['RR','RH'],**options)
    samples=[before[i] for i in range(len(before))]
    source=tmp_path/'original';source.mkdir()
    # The catalog's paths first move to a dedicated input root, then relocate it.
    for row in info.values():
        for key in ['raw_path','chandra_path']:
            if row.get(key):
                p=Path(row[key]);shutil.copyfile(p,source/p.name);row[key]=str(source/p.name)
        row['radio_paths']={k:str(source/Path(v).name) for k,v in row['radio_paths'].items()}
    shutil.copyfile(tmp_path/'T50kpcSUB.fits',source/'T50kpcSUB.fits')
    frozen=deepcopy(info);target=tmp_path/'relocated';source.rename(target)
    relocation(monkeypatch,tmp_path,source,target)
    other=tmp_path/'cwd';other.mkdir();monkeypatch.chdir(other)
    after=ClusterDataset(info,list(info),['RR','RH'],**options)
    assert info==frozen and len(after)==expected and after.keys==before.keys
    for i,sample in enumerate(samples):
        for key in ('raw','chandra','chandra_mask','label'):
            torch.testing.assert_close(sample[key],after[i][key],rtol=0,atol=0)


def test_frozen_json_byte_identity(tmp_path,monkeypatch):
    source=tmp_path/'old';target=tmp_path/'target';target.mkdir()
    data={'train':['a'],'validation':['b'],'test':['c'],'samples':{'a':{'raw_path':str(source/'a.fits')}}}
    p=target/'splits.json';p.write_text(json.dumps(data));before=p.read_bytes()
    relocation(monkeypatch,tmp_path,source,target)
    from clusterprep.rr_simulated import read_json
    loaded=read_json(source/'splits.json')
    assert loaded==data and p.read_bytes()==before
    mapped=relocate_tree(loaded)
    assert mapped['train']==loaded['train'] and mapped['samples']['a']['raw_path']==str(target/'a.fits')


def test_manifest_closure_labels_duplicates_and_ancestors(tmp_path):
    root=tmp_path/'project';root.mkdir();cfg=root/'clusterprep/configs';cfg.mkdir(parents=True)
    for label in ('DE','RR'):
        p=root/'data/RAW'/label/'cluster.fits';p.parent.mkdir(parents=True);p.write_bytes(b'original science')
    ancestor=root/'ancestor';ancestor.mkdir();torch.save({'weight':torch.ones(1)},ancestor/'best.pt')
    (ancestor/'config.json').write_text('{}');(ancestor/'splits.json').write_text('{"train":["a"],"validation":["b"],"test":["c"]}')
    parent=root/'parent';parent.mkdir();torch.save({'weight':torch.zeros(1)},parent/'best.pt')
    (parent/'config.json').write_text(json.dumps({'transfer':{'source_experiment':str(ancestor)}}))
    (parent/'splits.json').write_text('{}')
    settings={'data_dir':str(root/'data'),'experiments':[{'mode':'raw','transfer':{'source_experiment':str(parent)}}],
              'processed_dir':str(root/'regenerate')}
    p=cfg/'suite.json';p.write_text(json.dumps(settings));before=p.read_bytes()
    inv=Inventory(root);inv.add(p,'custom','experiment')
    records=inv.records();out=tmp_path/'inventory'
    manifest=write_inventory(out,root,records,inv.missing,inv.regenerable)
    assert manifest['complete'] and not inv.missing and p.read_bytes()==before
    assert any('ancestor/best.pt' in r['source'] for r in records)
    assert len(next(v for v in manifest['duplicate_content'].values() if len(v)==2))==2
    assert manifest['bytes']==sum(Path(r['source']).stat().st_size for r in records)
    assert not any('regenerate' in r['source'] for r in records)
    assert validate_inputs(out/'transfer_manifest.json')['verified']
    (ancestor/'best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError):validate_inputs(out/'transfer_manifest.json')
    assert 'rsync -anL' in (out/'rsync_dry_run.sh').read_text()
    assert '--delete' not in (out/'rsync_dry_run.sh').read_text()


def test_manifest_missing_is_not_complete(tmp_path):
    inv=Inventory(tmp_path);inv.add(tmp_path/'missing.fits','RAW','observation')
    result=write_inventory(tmp_path/'out',tmp_path,inv.records(),inv.missing,[])
    assert not result['complete'] and result['family_totals']['RAW']['missing']==1


def test_launcher_resolved_copy_preserves_scientific_values(tmp_path,monkeypatch):
    monkeypatch.setenv('CLUSTERPREP_PROJECT_ROOT',str(tmp_path))
    p=tmp_path/'fold.json';spec={'data_dir':'data','experiments':[{'batch_size':16,'seed':42,'patience':50,'device':'mps'}]}
    p.write_text(json.dumps(spec));before=p.read_bytes()
    resolved,kind=resolved_config(p,'cpu')
    assert resolved['experiments'][0]['batch_size']==16 and resolved['experiments'][0]['patience']==50
    assert not resolved['experiments'][0]['use_compile'] and p.read_bytes()==before
    q=tmp_path/'resolved.json';q.write_text(json.dumps(resolved))
    assert training_command(q,device='cuda:1',independent=True)[-2:]==['--device','cuda:1']
    resolved['experiments'][0]['cross_validation']={'enabled':True};q.write_text(json.dumps(resolved))
    with pytest.raises(ValueError,match='Internal CV'):training_command(q,independent=True)


def test_arbitrary_cwd_cli(tmp_path):
    cfg=tmp_path/'suite.json';cfg.write_text(json.dumps({'data_dir':'data','experiments':[{'name':'smoke','device':'cpu','use_compile':False}]}))
    env={**os.environ,'CLUSTERPREP_PROJECT_ROOT':str(tmp_path),'PYTHONDONTWRITEBYTECODE':'1'}
    # Absolute PYTHONPATH only for this checkout test; wheel smoke is separate.
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1]/'src')
    result=subprocess.run([sys.executable,'-m','clusterprep',str(cfg),'--dry-run'],cwd='/',env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_cpu_checkpoint_smoke():
    report=smoke('cpu')
    assert report['checkpoint_cpu_reload'] and not report['cuda_validated']


def test_slurm_launchers_only_generate_expected_commands(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    log=tmp_path/'commands.jsonl';bin_dir=tmp_path/'bin';bin_dir.mkdir()
    fake=bin_dir/'srun'
    fake.write_text('#!'+sys.executable+'\nimport json,os,sys\nwith open(os.environ["COMMAND_LOG"],"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n')
    fake.chmod(0o755)
    cfg=tmp_path/'fold_2.json';cfg.write_text('{}')
    env={**os.environ,'PATH':str(bin_dir)+os.pathsep+os.environ['PATH'],
         'COMMAND_LOG':str(log),'PYTHON_BIN':sys.executable,'CONFIG':str(cfg),
         'CONFIG_ROOT':str(tmp_path),'CLUSTERPREP_PROJECT_ROOT':str(tmp_path),
         'CLUSTERPREP_PATHS':str(tmp_path/'paths.json'),'OMP_NUM_THREADS':'1',
         'SLURM_ARRAY_TASK_ID':'2','CSCS_ENVIRONMENT':'site-approved'}
    for name in ('single_gpu','independent_folds'):
        result=subprocess.run(['bash',str(repo/f'hpc/slurm/{name}.sbatch')],env=env,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    commands=[json.loads(line) for line in log.read_text().splitlines()]
    assert len(commands)==3 and all(c[0]=='--environment=site-approved' for c in commands)
    assert commands[0][-3:]==['validate-env','--device','cuda']
    assert commands[1][-4:]==['run',str(cfg),'--device','cuda']
    assert commands[2][-5:]==['run',str(cfg),'--device','cuda','--independent']


def test_writable_roots_keep_input_checkpoints_and_run_suffixes(tmp_path,monkeypatch):
    root=tmp_path/'mirror';root.mkdir()
    profile=tmp_path/'paths.json'
    profile.write_text(json.dumps({'project_root':str(root),'roots':{'outputs':str(tmp_path/'runs'),'processed':str(tmp_path/'caches')}}))
    monkeypatch.setenv('CLUSTERPREP_PATHS',str(profile))
    monkeypatch.delenv('CLUSTERPREP_PROJECT_ROOT',raising=False)
    spec=resolve_config({'output_dir':'results/fold_0','checkpoint':'results/source/best.pt','processed_dir':'processed/radio'},config_path=root/'config.json')
    assert spec['output_dir']==str(tmp_path/'runs/results/fold_0')
    assert spec['checkpoint']==str(root/'results/source/best.pt')
    assert spec['processed_dir']==str(tmp_path/'caches/processed/radio')
    assert resolve_config(spec,config_path=root/'config.json')==spec
