"""Prepare aligned local features only; no task-model training or predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from configs import config as user
from src.classification import settings as c
from src.classification.extract_features import query_features
from src.classification.util.data import member_frame

CHANNELS = ['SS3_C','SS3_H','SS3_E'] + ['SS8_'+x for x in 'GHIBESTC'] + ['RSA','Disorder','sin_phi','cos_phi','sin_psi','cos_psi']

def ss3_records(frame, partition):
    folder = Path(user.SS3_INPUT_DIR) / user.DATASET
    csv = folder / (partition+'.csv')
    js = folder / (partition+'.json')
    if js.exists():
        return json.loads(js.read_text(encoding='utf-8-sig'))
    if csv.exists():
        table = pd.read_csv(csv, keep_default_na=False)
        required = {'member_id','position','SS3_C','SS3_H','SS3_E'}
        if not required.issubset(table):raise ValueError('SS3 CSV columns: '+','.join(sorted(required)))
        if not set(table.member_id).issubset(set(frame.member_id)):raise ValueError('Unknown SS3 member IDs')
        result = {}
        for row in frame.itertuples():
            part = table[table.member_id==row.member_id].sort_values('position')
            if part.empty:continue
            if part.position.tolist()!=list(range(1,len(row.sequence)+1)):raise ValueError('SS3 positions must be 1-based, complete and unique')
            if 'residue' in part and ''.join(part.residue)!=row.sequence:raise ValueError('SS3 residue sequence mismatch')
            result[row.member_id]={'sequence':row.sequence,'probabilities':part[['SS3_C','SS3_H','SS3_E']].to_numpy(float).tolist()}
        return result
    return {}

def save_partition(frame, esm, offsets, raw, folder):
    # Validate and align SS3 probabilities before writing the local canonical17 container.
    assert not set(raw)-set(frame.member_id)
    values = np.full((int(offsets[-1]),17),np.nan,dtype=np.float32)
    valid = np.zeros(values.shape,dtype=bool);available=np.zeros(len(frame),dtype=bool)
    for i,row in enumerate(frame.itertuples()):
        if row.member_id not in raw:continue
        item=raw[row.member_id];assert item['sequence']==row.sequence
        probs=np.asarray(item['probabilities'],dtype=np.float32)
        assert probs.shape==(len(row.sequence),3) and np.isfinite(probs).all()
        assert (probs>=0).all() and (probs<=1).all() and np.allclose(probs.sum(-1),1,atol=2e-6,rtol=0)
        a,b=offsets[i:i+2];values[a:b,:3]=probs;valid[a:b,:3]=True;available[i]=True
    if not available.all() and not user.ALLOW_MISSING_STRUCTURE:
        raise ValueError('Incomplete NetSurfP SS3. Supply all members or explicitly enable missing-structure fallback.')
    folder.mkdir(parents=True,exist_ok=True)
    shared=dict(member_ids=frame.member_id.to_numpy(str),offsets=offsets)
    for i,layer in enumerate((2,4,6)):
        np.savez_compressed(folder/f'layer_{layer}.npz',**shared,values=esm[:,i,:])
    np.savez_compressed(folder/'nsp_residues.npz',**shared,sequence_sha256=frame.sequence_sha256.to_numpy(str),
                        values=values,valid_mask=valid,structure_available=available,feature_names=np.asarray(CHANNELS))

def main():
    root=Path(user.FEATURE_DIR).expanduser().resolve()
    if (root/'esm2').is_dir():raise ValueError('Original cache layout detected: reuse directly; choose a separate FEATURE_DIR for new extraction.')
    cfg=c.settings()
    # Export every partition before requesting externally predicted SS3.
    for part in ['Train',*cfg['data']['tests']]:
        members=member_frame(cfg['data']['train'] if part=='Train' else cfg['data']['tests'][part])
        inputs=root/'inputs'/user.DATASET;inputs.mkdir(parents=True,exist_ok=True)
        (inputs/(part+'.fasta')).write_text(''.join('>'+r.member_id+'\n'+r.sequence+'\n' for r in members.itertuples()),encoding='utf-8')
    for partition in ['Train',*cfg['data']['tests']]:
        frame=member_frame(cfg['data']['train'] if partition=='Train' else cfg['data']['tests'][partition])
        folder=root/user.DATASET/partition
        files=[folder/f'layer_{k}.npz' for k in (2,4,6)]+[folder/'nsp_residues.npz']
        if all(p.exists() for p in files):
            from src.classification.util.data import load_dataset
            load_dataset(cfg,partition)
            print(partition,'existing aligned features validated');continue
        if any(p.exists() for p in files):raise FileExistsError('Incomplete feature partition; inspect it before rerunning: '+str(folder))
        inputs=root/'inputs'/user.DATASET;inputs.mkdir(parents=True,exist_ok=True)
        fasta=inputs/(partition+'.fasta')
        fasta.write_text(''.join('>'+r.member_id+'\n'+r.sequence+'\n' for r in frame.itertuples()),encoding='utf-8')
        raw=ss3_records(frame,partition)
        if not user.ALLOW_MISSING_STRUCTURE and set(raw)!=set(frame.member_id):
            raise FileNotFoundError('FASTA exported to '+str(fasta)+'. Run NetSurfP externally and supply aligned SS3 under SS3_INPUT_DIR; see README.md.')
        folder.mkdir(parents=True,exist_ok=True)
        tmp=folder/'esm2_L246_work.npz'
        if tmp.exists():raise FileExistsError('Inspect interrupted extraction: '+str(tmp))
        local=dict(cfg,predict_esm_cache=None)
        esm,offsets=query_features(frame,local,tmp)
        save_partition(frame,esm,offsets,raw,folder)
        tmp.unlink()  # only this generated temporary combined-layer copy
        print(partition,'saved',len(frame),'members to',folder)

if __name__=='__main__':main()
