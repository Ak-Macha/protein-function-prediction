"""Full CAFA5 project runner. Put next to existing pilot.py. No sample caps.
Outputs are isolated from older experiments. Re-run same command to resume.
AlphaFold acquisition checks every eligible accession; only verified sequence-matched
structures enter its comparison. Internet needed for ESM weights and AFDB.
"""
import argparse
import csv
import json
import platform
import importlib.metadata
import pickle
import shutil
import subprocess
import time
import warnings
import hashlib
import tempfile
import re
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import pilot
import gzip
import io
import tarfile
from urllib.parse import urljoin
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

def read_data(root, ontology=None):
    seq, _, _ = pilot.load_fasta(root / 'train_sequences.fasta')
    nodes, aliases, ancestors, _ = ontology or pilot.load_ontology(root / 'go-basic.obo')
    labels, _, _, _ = pilot.load_annotations(root / 'train_terms.tsv', nodes, aliases, ancestors)
    ids = sorted(p for p in seq if seq[p] and labels.get(p))
    return seq, labels, ids


def fasta(path, seq, ids):
    with path.open('w') as f:
        for p in ids:
            f.write(f'>{p}\n{seq[p]}\n')


def command(args):
    print('Running:', ' '.join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def cluster(seq, ids, out, args):
    """MMseqs2 cluster membership, unioned across exact duplicates.
    Clustering is heuristic, not a guarantee that all cross-cluster pairs are below the identity cutoff.
    """
    work = out / 'clustering'
    work.mkdir(exist_ok=True)
    fasta(work/'eligible.fasta', seq, ids)
    prefix = work/'clusters'
    command(['mmseqs','easy-cluster',work/'eligible.fasta',prefix,work/'tmp',
             '--min-seq-id',args.identity,'-c',args.coverage,'--cov-mode','0',
             '--cluster-mode','1','--threads',args.threads])
    parent = {p:p for p in ids}
    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p=parent[p]
        return p
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:
            parent[max(a,b)]=min(a,b)
    with Path(str(prefix)+'_cluster.tsv').open() as f:
        for line in f:
            a,b=line.rstrip('\n').split('\t')[:2]
            union(a,b)
    seen={}
    for p in ids:
        if seq[p] in seen:
            union(p,seen[seq[p]])
        else:
            seen[seq[p]]=p
    groups={p:find(p) for p in ids}
    pilot.write_csv(
        out/'groups.csv',
        ['accession','group_id'],
        [dict(accession=p,group_id=groups[p]) for p in ids]
    )
    return groups


# ---------------------------------------------------------------------------
# Classifier training and prediction (shared by the full and matched runners)
# ---------------------------------------------------------------------------

def fit_model(name, x, y, seed, threads):
    """Fit a multi-label classifier using the historical hyperparameters.

    LR and XGBoost fit one binary classifier per GO term. RF and MLP use
    scikit-learn's native multi-output/multi-label implementations.
    Constant labels are handled without fitting a binary classifier.
    """
    prevalence = y.mean(axis=0)
    varying = np.flatnonzero((prevalence > 0) & (prevalence < 1))
    if name == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=3,
            max_features='sqrt', random_state=seed, n_jobs=threads,
        )
        model.fit(x, y if y.shape[1] > 1 else y[:, 0])
        return model

    if name == 'mlp':
        if not len(varying):
            return varying, None, prevalence
        model = MLPClassifier(
            hidden_layer_sizes=(128,), max_iter=35, batch_size=256,
            random_state=seed, early_stopping=False,
        )
        model.fit(x, y[:, varying] if len(varying) > 1 else y[:, varying[0]])
        return varying, model, prevalence

    if name == 'xgboost':
        from xgboost import XGBClassifier
    elif name != 'logistic_regression':
        raise ValueError(f'Unknown classifier: {name}')

    models = []
    for column in range(y.shape[1]):
        if prevalence[column] in (0, 1):
            models.append(float(prevalence[column]))
            continue
        if name == 'logistic_regression':
            model = LogisticRegression(
                solver='liblinear', C=1, max_iter=1000, tol=1e-4, random_state=seed,
            )
        else:
            model = XGBClassifier(
                n_estimators=60, max_depth=4, learning_rate=.1,
                tree_method='hist', max_bin=64, n_jobs=threads,
                random_state=seed, eval_metric='logloss',
            )
        model.fit(x, y[:, column])
        models.append(model)
        if (column + 1) % 50 == 0:
            print(f'  {name}: {column + 1}/{y.shape[1]} labels', flush=True)
    return models


def predict(name, model, x, n_terms):
    """Return one positive-class score for every protein and every GO term."""
    if name == 'random_forest':
        probabilities = model.predict_proba(x)
        probabilities = probabilities if isinstance(probabilities, list) else [probabilities]
        classes = model.classes_ if isinstance(model.classes_, list) else [model.classes_]
        scores = np.column_stack([
            p[:, list(c).index(1)] if 1 in c else np.zeros(len(x))
            for p, c in zip(probabilities, classes)
        ])
    elif name == 'mlp':
        varying, classifier, prevalence = model
        scores = np.tile(prevalence, (len(x), 1))
        if classifier is not None:
            probabilities = classifier.predict_proba(x)
            scores[:, varying] = probabilities[:, 1, None] if len(varying) == 1 else probabilities
    elif name in ('logistic_regression', 'xgboost'):
        scores = np.column_stack([
            np.full(len(x), classifier) if isinstance(classifier, float)
            else classifier.predict_proba(x)[:, 1]
            for classifier in model
        ])
    else:
        raise ValueError(f'Unknown classifier: {name}')
    if scores.shape != (len(x), n_terms):
        raise ValueError(f'Unexpected prediction shape: {scores.shape}')
    return scores


def homology(train, seq, y, query, qseq, out, threads):
    """Best local sequence match transfers observed training labels, weighted by identity.
    No hit = zero scores; no validation labels are used. DB construction included in fit cost.
    """
    work=out/'homology'
    work.mkdir(exist_ok=True)
    start=time.perf_counter()
    fasta(work/'train.fa',seq,train)
    command(['mmseqs','createdb',work/'train.fa',work/'train_db'])
    fit=time.perf_counter()-start
    start=time.perf_counter()
    fasta(work/'query.fa',qseq,query)
    command(['mmseqs','createdb',work/'query.fa',work/'query_db'])
    command([
        'mmseqs',
        'search',
        work/'query_db',
        work/'train_db',
        work/'hits_db',
        work/'tmp',
        '--threads',
        threads,
        '-e',
        '0.001',
        '-c',
        '0.5',
        '--cov-mode',
        '0',
        '--max-seqs',
        '100'
    ])
    command([
        'mmseqs',
        'convertalis',
        work/'query_db',
        work/'train_db',
        work/'hits_db',
        work/'hits.tsv',
        '--format-output',
        'query,target,pident,bits',
        '--threads',
        threads
    ])
    ti={p:i for i,p in enumerate(train)}
    qi={p:i for i,p in enumerate(query)}
    best={}
    scores=np.zeros((len(query),y.shape[1]))
    with (work/'hits.tsv').open() as f:
        for line in f:
            q,t,ident,bits=line.strip().split('\t')
            key=(float(bits),float(ident),t)
            if q not in best or key>best[q]:
                best[q]=key
    for q,(_,ident,t) in best.items():
        scores[qi[q]]=y[ti[t]]*(ident/100)
    return scores,fit,start,len(best)


def figures(out, rows, curves, y, predictions):
    names=[r['method'] for r in rows]
    labels=[n.replace('_',' ') for n in names]
    fig,ax=plt.subplots(figsize=(9,4.8))
    z=np.arange(len(rows))
    w=.37
    ax.bar(z-w/2,[r['restricted_mf_fmax'] for r in rows],w,label='Restricted MF F-max')
    ax.bar(z+w/2,[r['micro_ap'] for r in rows],w,label='Micro average precision')
    ax.set_xticks(z,labels,rotation=20,ha='right')
    ax.set_ylim(0,1)
    ax.legend()
    ax.set_ylabel('Score')
    fig.tight_layout()
    fig.savefig(out/'performance.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    times=[r['inference_seconds'] for r in rows]
    fs=[r['restricted_mf_fmax'] for r in rows]
    for i,n in enumerate(labels):
        ax.scatter(times[i],fs[i])
        ax.annotate(n,(times[i],fs[i]),xytext=(4,5),textcoords='offset points',fontsize=8)
    front=[i for i in range(len(rows)) if not any(times[j]<=times[i] and fs[j]>=fs[i] and (times[j]<times[i] or fs[j]>fs[i]) for j in range(len(rows)))]
    front.sort(key=lambda i:times[i])
    ax.plot(
        [times[i] for i in front],
        [fs[i] for i in front],
        linestyle='--',
        alpha=.6,
        label='Pareto frontier'
    )
    ax.set_xscale('log')
    ax.set_xlabel('Batch inference seconds (log scale)')
    ax.set_ylabel('Restricted MF F-max')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'efficiency.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for n,c in curves.items():
        ax.plot([r['recall'] for r in c],[r['precision'] for r in c],label=n.replace('_',' '))
    ax.set(
        xlim=(0,1.02),
        ylim=(0,1.02),
        xlabel='Protein-averaged recall',
        ylabel='Protein-averaged precision'
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'precision_recall.png',dpi=180)
    plt.close(fig)
    return [names[i] for i in front]


def structure_vector(path, sequence):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    model = next(PDBParser(QUIET=True).get_structure('protein', str(path) if isinstance(path,(str,Path)) else path).get_models())
    for chain in model:
        residues = [r for r in chain if r.id[0] == ' ']
        if ''.join(seq1(r.resname, undef_code='X') for r in residues) != sequence:
            continue
        if len(residues) < 2 or not all('CA' in r for r in residues):
            continue
        ca = np.array([r['CA'].coord for r in residues], dtype=float)
        conf = np.array([r['CA'].bfactor for r in residues], dtype=float)
        if not np.isfinite(ca).all() or not np.isfinite(conf).all() or np.any((conf<0)|(conf>100)):
            continue
        radius = np.sqrt(np.mean(np.sum((ca-ca.mean(axis=0))**2, axis=1)))
        extents = np.linalg.eigvalsh(np.cov(ca.T, bias=True)).clip(0)**.5
        pairs = cKDTree(ca).query_pairs(8.0, output_type='ndarray')
        pairs = pairs[np.abs(pairs[:,0]-pairs[:,1])>2]
        degree = np.bincount(pairs.ravel(), minlength=len(ca))
        possible = max(1,(len(ca)-2)*(len(ca)-3)/2)
        return np.array([radius, *extents, len(pairs)/possible, degree.mean(), degree.std(),
                         (degree==0).mean(), *np.quantile(degree,[.25,.5,.75]),
                         conf.mean(),conf.std(),(conf>=70).mean(),(conf>=90).mean()], dtype=np.float32)
    raise ValueError('No complete chain exactly matches the CAFA sequence')


class ESM:
    def __init__(self,args):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch=torch
        self.device=args.device
        self.batch=args.batch_size
        self.limit=args.chunk_length
        torch.set_num_threads(args.threads)
        self.tokenizer=AutoTokenizer.from_pretrained(
            args.esm_model,
            local_files_only=not args.download_model,
            trust_remote_code=False
        )
        self.model=AutoModel.from_pretrained(
            args.esm_model,
            local_files_only=not args.download_model,
            trust_remote_code=False,
            use_safetensors=True
        ).eval().to(self.device)
    def __call__(self,seqs):
        # Chunk long sequences rather than truncating; length-weighted mean excludes special tokens.
        pieces=[]
        owners=[]
        for i,s in enumerate(seqs):
            s=''.join(a if a in pilot.AA else 'X' for a in s)
            for j in range(0,len(s),self.limit):
                pieces.append(s[j:j+self.limit])
                owners.append(i)
        totals=np.zeros((len(seqs),self.model.config.hidden_size),dtype=np.float64)
        counts=np.zeros(len(seqs))
        for j in range(0,len(pieces),self.batch):
            if j % (self.batch * 25) == 0:
                print(f'  ESM-2 chunks {j}/{len(pieces)}', flush=True)
            chunk=pieces[j:j+self.batch]
            inputs=self.tokenizer(chunk,padding=True,return_tensors='pt',return_special_tokens_mask=True)
            special=inputs.pop('special_tokens_mask').to(self.device)
            inputs={k:v.to(self.device) for k,v in inputs.items()}
            mask=inputs['attention_mask'].bool() & ~special.bool()
            with self.torch.inference_mode():
                h=self.model(**inputs).last_hidden_state
                sums=(h*mask.unsqueeze(-1)).sum(1).cpu().numpy()
                lens=mask.sum(1).cpu().numpy()
            if not np.array_equal(lens,[len(s) for s in chunk]):
                raise ValueError('Tokenizer did not produce one residue token per amino acid')
            for k,owner in enumerate(owners[j:j+self.batch]):
                totals[owner]+=sums[k]
                counts[owner]+=lens[k]
        if np.any(counts==0):
            raise ValueError('Empty protein')
        return (totals/counts[:,None]).astype(np.float32)





def atomic_json(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def atomic_npz(path, **arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def feature_blocks(out, name, ids, fn, block_size=128):
    """Checkpoint computed features and measured extraction time for every protein."""
    cache=out/'feature_cache'/name
    cache.mkdir(parents=True,exist_ok=True)
    arrays=[]
    timings=[]
    for i in range(0,len(ids),block_size):
        block=ids[i:i+block_size]
        path=cache/f'{i:07d}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if z['ids'].tolist()!=block:
                    raise RuntimeError(f'Cache split mismatch: {path}')
                arr=z['x']
                elapsed=float(z['seconds'])
        else:
            t=time.perf_counter()
            arr=np.asarray(fn(block),dtype=np.float32)
            elapsed=time.perf_counter()-t
            if arr.shape[0]!=len(block) or not np.isfinite(arr).all():
                raise ValueError('Invalid feature block')
            atomic_npz(path,ids=np.array(block),x=arr,seconds=elapsed)
        arrays.append(arr)
        timings.extend([elapsed/len(block)]*len(block))
        if i==0 or (i//block_size+1)%10==0 or i+block_size>=len(ids):
            print(f'{name}: {min(i+block_size,len(ids)):,}/{len(ids):,} proteins ready',flush=True)
    return np.concatenate(arrays),np.asarray(timings)


AFDB_BULK = 'https://ftp.ebi.ac.uk/pub/databases/alphafold/v6/'


def structure_cache_path(cache, pid):
    return cache/(hashlib.sha256(pid.encode()).hexdigest()+'.json')


def archive_records(fileobj, wanted, seq, cache, source, start_offset=0, progress=None):
    """Stream official tar members, retaining only matching CAFA descriptors.
    Never extract archive paths to disk. Missing entries are not marked absent.
    """
    count=0
    found=0
    offset=start_offset
    with tarfile.open(fileobj=fileobj, mode='r|') as bundle:
        for member in bundle:
            count+=1
            match=re.fullmatch(r'AF-(.+)-F[0-9]+-model_v6\.pdb\.gz',Path(member.name).name)
            if member.isfile() and match and match[1] in wanted:
                pid=match[1]
                handle=bundle.extractfile(member)
                if handle is None:
                    raise IOError('Cannot read archive member '+member.name)
                raw=gzip.decompress(handle.read())
                t=time.perf_counter()
                try:
                    vector=structure_vector(io.StringIO(raw.decode('ascii')),seq[pid]).tolist()
                except (ValueError,KeyError,IndexError):
                    vector=None
                elapsed=time.perf_counter()-t
                if vector is not None:
                    atomic_json(structure_cache_path(cache,pid),dict(
                        status='available',
                        acquisition=0.,
                        parse=elapsed,
                        vector=vector,
                        source=source+'#'+member.name,
                        sha256=hashlib.sha256(raw).hexdigest()
                    ))
                    wanted.remove(pid)
                    found+=1
            offset=start_offset+member.offset_data+((member.size+511)//512)*512
            if progress and count%1000==0:
                progress(offset,count,found)
    return offset,count,found


def bulk_acquire(out, seq, ids, cache, data_dir):
    """Read Swiss-Prot and relevant reference-proteome archives first.
    Checkpoint tar byte offsets and descriptors; use HTTP Range only when supported.
    Unresolved accessions are still sent to the individually paced API afterwards.
    """
    import requests
    wanted={pid for pid in ids if not structure_cache_path(cache,pid).exists()}
    state_path=out/'structure_bulk_progress.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    tax={}
    with (data_dir/'train_sequences.fasta').open() as handle:
        for line in handle:
            if line.startswith('>'):
                pid=pilot.accession(line[1:])
                match=re.search(r'\bOX=(\d+)',line)
                if pid in wanted and match:
                    tax[pid]=match[1]
    with requests.Session() as session:
        session.headers.update({'User-Agent':'CAFA5-course-research/1.0 (bulk archive retrieval)','Accept-Encoding':'identity'})
        def scan(name):
            nonlocal wanted
            url=urljoin(AFDB_BULK,name)
            entry=state.setdefault(name,dict(offset=0,wall_seconds=0.,complete=False))
            if entry['complete']:
                print('Bulk archive already scanned:',name,flush=True)
                return
            offset=entry['offset']
            headers={'Range':f'bytes={offset}-'} if offset else {}
            print(f'AlphaFold bulk: {name}; {len(wanted):,} candidates unresolved',flush=True)
            started=time.perf_counter()
            prior=entry['wall_seconds']
            with session.get(url,headers=headers,stream=True,timeout=(30,180)) as response:
                response.raise_for_status()
                # Do not append a full response to a partial tar stream.
                if offset and response.status_code==200:
                    offset=0
                    entry['offset']=0
                    print('Server does not support resume; rescanning with saved descriptors.',flush=True)
                if response.status_code==206 and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise IOError('Unexpected archive Range response')
                # A release archive is expected to be immutable. Verify ETag if supplied.
                etag=response.headers.get('ETag')
                if entry.get('etag') and etag and entry['etag']!=etag:
                    raise IOError('Archive changed; cannot safely resume this release')
                entry['etag']=etag
                def progress(pos,count,found):
                    entry.update(offset=pos,wall_seconds=prior+time.perf_counter()-started)
                    atomic_json(state_path,state)
                    if count%10000==0:
                        print(f'  {name}: {pos/1e9:.2f} GB scanned; {len(wanted):,} candidates unresolved',flush=True)
                offset,count,found=archive_records(response.raw,wanted,seq,cache,url,offset,progress)
                # tarfile stops at end markers. Drain the tiny trailing padding and
                # verify full HTTP transfer rather than accepting a truncated archive.
                while response.raw.read(1024*1024):
                    pass
                content_length=response.headers.get('Content-Length')
                if content_length and response.raw.tell()!=int(content_length):
                    raise IOError('Incomplete archive HTTP transfer')
            entry.update(offset=offset,wall_seconds=prior+time.perf_counter()-started,complete=True)
            atomic_json(state_path,state)
            print(f'  Archive done: {found:,} newly matched structures; {len(wanted):,} unresolved',flush=True)
        if wanted:
            scan('swissprot_pdb_v6.tar')
        if wanted:
            response=session.get(AFDB_BULK,timeout=(30,90))
            response.raise_for_status()
            names=sorted(set(re.findall(r'UP[0-9]+_[0-9]+_[A-Za-z0-9_.-]+_v6\.tar',response.text)))
            if not names:
                raise RuntimeError('Could not read AFDB proteome archive listing; no remaining candidates were discarded.')
            for name in sorted(names,key=lambda n:-sum(tax.get(p)==n.split('_')[1] for p in wanted)):
                tid=name.split('_')[1]
                if any(tax.get(p)==tid for p in wanted):
                    scan(name)
    return sum(float(v.get('wall_seconds',0.)) for v in state.values())


def acquire_structures(out, seq, ids, local_dir, data_dir):
    """Bulk v6 archives first; then paced API for every remaining accession."""
    import requests
    cache=out/'structure_cache'
    cache.mkdir(exist_ok=True)
    usable={}
    times={}
    availability=[]
    # Consume any verified local PDBs before accessing the network.
    for pid in ids:
        path=structure_cache_path(cache,pid)
        local=local_dir/(pid+'.pdb')
        if not path.exists() and local.is_file():
            t=time.perf_counter()
            try:
                vector=structure_vector(local,seq[pid]).tolist()
            except (ValueError,KeyError,IndexError):
                continue
            atomic_json(path,dict(
                status='available',
                acquisition=0.,
                parse=time.perf_counter()-t,
                vector=vector,
                source='local',
                sha256=pilot.sha256(local)
            ))
    bulk_seconds=bulk_acquire(out,seq,ids,cache,data_dir)
    # Respect throttling, not a workaround for access restrictions. At most one
    # individual request per two seconds; honor Retry-After and back off on 429.
    last_request=0.
    def get(session,url,timeout):
        nonlocal last_request
        for attempt in range(5):
            time.sleep(max(0.,2.-(time.monotonic()-last_request)))
            last_request=time.monotonic()
            response=session.get(url,timeout=timeout)
            if response.status_code not in (429,500,502,503,504):
                return response
            header=response.headers.get('Retry-After')
            delay=60.*2**attempt
            if header:
                try:
                    delay=max(delay,float(header))
                except ValueError:
                    try:
                        delay=max(delay,(parsedate_to_datetime(header)-datetime.now(timezone.utc)).total_seconds())
                    except (ValueError,TypeError):
                        pass
            status=response.status_code
            response.close()
            if attempt==4:
                raise RuntimeError(f'AFDB returned HTTP {status} repeatedly. Resume later; accession not marked absent.')
            print(f'AFDB HTTP {status}: respecting server cooldown ({delay:.0f} s).',flush=True)
            time.sleep(delay)
    def fetch(session,pid):
        t=time.perf_counter()
        parse=0.
        vector=None
        source=None
        digest=None
        if not re.fullmatch(r'[A-Za-z0-9_-]+',pid):
            return dict(status='invalid_accession',acquisition=0.,parse=0.,vector=None)
        response=get(session,'https://alphafold.ebi.ac.uk/api/prediction/'+pid,(15,90))
        if response.status_code==404:
            return dict(status='not_found',acquisition=time.perf_counter()-t,parse=parse,vector=None)
        response.raise_for_status()
        entries=response.json()
        if isinstance(entries,dict):
            entries=[entries]
        if not isinstance(entries,list):
            raise ValueError('Unexpected AFDB response')
        status='no_matching_structure' if entries else 'not_found'
        for item in entries:
            url=item.get('pdbUrl')
            reported=item.get('uniprotSequence') or item.get('sequence')
            if reported and reported!=seq[pid]:
                continue
            if not url or not url.startswith(('https://alphafold.ebi.ac.uk/','https://alphafold.com/')):
                continue
            result=get(session,url,(15,120))
            if result.status_code==404:
                raise RuntimeError('AFDB listed a missing PDB; retry later')
            result.raise_for_status()
            t1=time.perf_counter()
            try:
                vector=structure_vector(io.StringIO(result.content.decode('ascii')),seq[pid]).tolist()
            except (ValueError,KeyError,IndexError):
                vector=None
            parse+=time.perf_counter()-t1
            if vector is not None:
                status='available'
                source=url
                digest=hashlib.sha256(result.content).hexdigest()
                break
        return dict(
            status=status,
            acquisition=max(0.,time.perf_counter()-t-parse),
            parse=parse,
            vector=vector,
            source=source,
            sha256=digest
        )
    pending=sum(not structure_cache_path(cache,p).exists() for p in ids)
    print(f'AlphaFold bulk complete; {pending:,} accessions still need individual checks.',flush=True)
    with requests.Session() as session:
        session.headers['User-Agent']='CAFA5-course-research/1.0 (paced sequential structure retrieval)'
        for i,pid in enumerate(ids):
            path=structure_cache_path(cache,pid)
            if path.exists():
                rec=json.loads(path.read_text())
            else:
                try:
                    rec=fetch(session,pid)
                except Exception as exc:
                    raise RuntimeError(f'AlphaFold acquisition stopped at {pid} ({i+1}/{len(ids)}): {exc}. Run the same command again to resume; this protein is not marked absent.') from exc
                atomic_json(path,rec)
            if rec['vector'] is not None:
                usable[pid]=np.array(rec['vector'],dtype=np.float32)
                times[pid]=rec['parse']
            availability.append(dict(
                accession=pid,
                status=rec['status'],
                acquisition_seconds=rec['acquisition'],
                parse_seconds=rec['parse'],
                source=rec.get('source'),
                sha256=rec.get('sha256')
            ))
            if (i+1)%100==0 or i+1==len(ids):
                print(f'AlphaFold checked {i+1:,}/{len(ids):,}; usable {len(usable):,}',flush=True)
    pilot.write_csv(out/'structure_availability.csv',list(availability[0]),availability)
    return usable,times,availability,bulk_seconds


def evaluate_method(
    out,
    name,
    classifier,
    xt,
    xv,
    yt,
    yv,
    columns,
    feature_train,
    feature_val,
    args,
    external=None
):
    """Each model is independently checkpointed. Feature times reflect initial extraction."""
    cache=out/'checkpoints'
    cache.mkdir(exist_ok=True)
    path=cache/(name+'.npz')
    if path.exists():
        print('Already completed:',out.name,name,flush=True)
        return
    print('Training',out.name,name,flush=True)
    start=time.perf_counter()
    scaler=None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        if classifier=='frequency':
            model=yt.mean(axis=0)
        else:
            if classifier in ('logistic_regression','mlp'):
                scaler=StandardScaler()
                xt=scaler.fit_transform(xt)
            model=fit_model(classifier,xt,yt,args.seed,args.threads)
    fit=time.perf_counter()-start
    with tempfile.TemporaryFile() as f:
        pickle.dump((model,scaler),f,protocol=pickle.HIGHEST_PROTOCOL)
        size=f.tell()
    times=[]
    for _ in range(args.repeats):
        t=time.perf_counter()
        scores=np.tile(model,(len(yv),1)) if classifier=='frequency' else predict(
            classifier,
            model,
            scaler.transform(xv) if scaler is not None else xv,
            yv.shape[1]
        )
        scores=np.asarray(scores,dtype=np.float32)
        pilot.propagate_scores(scores,columns)
        times.append(time.perf_counter()-t)
    metrics,curve=pilot.evaluate(yv,scores,np.linspace(0,1,101))
    row=dict(
        method=name,
        **metrics,
        fit_seconds=fit+feature_train,
        training_feature_seconds=feature_train,
        inference_seconds=float(np.median(times))+feature_val,
        inference_feature_seconds=feature_val,
        batch_size=len(yv),
        serialized_classifier_bytes=size,
        convergence_warnings='; '.join(str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning))
    )
    atomic_npz(path,row=json.dumps(row),curve=json.dumps(curve),scores=scores)
    print(f'{name}: F-max={metrics["restricted_mf_fmax"]:.4f}; AP={metrics["micro_ap"]:.4f}',flush=True)


def publish(out, names, train, val, terms, yt, yv, meta, plot=True):
    rows=[]
    curves={}
    for name in names:
        path=out/'checkpoints'/(name+'.npz')
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as z:
            rows.append(json.loads(str(z['row'])))
            curves[name]=json.loads(str(z['curve']))
    if not rows:
        return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    pilot.write_csv(out/'metrics.csv',fields,rows)
    pilot.write_csv(
        out/'threshold_metrics.csv',
        ['method',*next(iter(curves.values()))[0]],
        [dict(method=n,**r) for n,c in curves.items() for r in c]
    )
    pilot.write_csv(
        out/'split.csv',
        ['accession','split'],
        [dict(accession=p,split=s) for s,ids in [('train',train),('validation',val)] for p in ids]
    )
    pilot.write_csv(
        out/'term_support.csv',
        ['go_id','train_positive','validation_positive'],
        [dict(
            go_id=t,
            train_positive=int(yt[:,j].sum()),
            validation_positive=int(yv[:,j].sum())
        ) for j,t in enumerate(terms)]
    )
    # Compute the frontier even when intermediate figure generation is disabled.
    if plot:
        frontier = figures(out, rows, curves, yv, {})
    else:
        frontier = [row['method'] for row in sorted(rows, key=lambda r: r['inference_seconds'])
                    if not any(other['inference_seconds'] <= row['inference_seconds']
                               and other['restricted_mf_fmax'] >= row['restricted_mf_fmax']
                               and (other['inference_seconds'] < row['inference_seconds']
                                    or other['restricted_mf_fmax'] > row['restricted_mf_fmax'])
                               for other in rows)]
    best=max(rows,key=lambda r:r['restricted_mf_fmax'])
    qualifying=[r['method'] for r in rows if r['method']!=best['method'] and r['restricted_mf_fmax']>=best['restricted_mf_fmax']-.05 and r['inference_seconds']<=best['inference_seconds']*.5]
    atomic_json(out/'summary.json',dict(
        **meta,
        train=len(train),
        validation=len(val),
        retained_terms=len(terms),
        go_ids=terms,
        completed_methods=[r['method'] for r in rows],
        expected_methods=names,
        pareto_frontier=frontier,
        best_fmax=best['method'],
        within_005_and_half_time=qualifying,
        timing='Initial measured feature extraction + median repeated classifier prediction/postprocessing; excludes model loading and AlphaFold acquisition; cached timings are retained; not a cold-start timing.'
    ))
    lines=[
        '# '+out.name+' — restricted MF internal validation',
        f'{len(train):,} train / {len(val):,} validation proteins; {len(terms)} labels.',
        '',
        '| Method | F-max | Micro AP | Fit seconds | Inference seconds |',
        '|---|---:|---:|---:|---:|'
    ]
    lines += [f'| {r["method"]} | {r["restricted_mf_fmax"]:.4f} | {r["micro_ap"]:.4f} | {r["fit_seconds"]:.3f} | {r["inference_seconds"]:.3f} |' for r in rows]
    lines += [
        '',
        'Methods meeting the predefined tradeoff versus best F-max: '+(', '.join(qualifying) or 'none'),
        'Not official CAFA temporal validation. Missing annotations are not verified negatives. Fixed hyperparameters. Compare only matched proteins.'
    ]
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    if len(rows)==len(names):
        atomic_npz(out/'targets.npz',accessions=np.array(val),go_ids=np.array(terms),targets=yv)


def notebook(out):
    def cell(kind, source):
        x=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=='code':
            x.update(execution_count=None,outputs=[])
        return x
    cells=[cell('markdown','# Full CAFA5 benchmark plots\nRun cells independently. Each experiment is separate because AlphaFold has a matched availability subset.\nOnly completed results are loaded. Synthetic smoke-test results are not biological evidence.'),cell('code', '''from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
root = Path('.')
if not (root/'configuration.json').exists(): root = Path('outputs/full_project')
if not (root/'configuration.json').exists(): raise FileNotFoundError('Open notebook from outputs/full_project or project root')
colors = ['#457b9d', '#a8dadc']
def read(path):
    with path.open() as f: return list(csv.DictReader(f))
''')]
    for stage,title in [
        ('sequence','Classifier comparison'),
        ('esm','ESM-2 comparison'),
        ('structure','AlphaFold comparison')
    ]:
        cells.append(cell('markdown','## '+title))
        cells.append(cell('code',f'''folder = root / {stage!r}
if not (folder/'metrics.csv').exists():
    print('Experiment not finished yet')
else:
    rows = read(folder/'metrics.csv')
    labels = [r['method'].replace('_',' ') for r in rows]
    x = np.arange(len(rows)); width = .36
    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(x-width/2, [float(r['restricted_mf_fmax']) for r in rows], width, label='F-max', color=colors[0])
    ax.bar(x+width/2, [float(r['micro_ap']) for r in rows], width, label='Micro AP', color=colors[1])
    ax.set(xticks=x, xticklabels=labels, ylabel='Score', ylim=(0,1), title={title!r})
    plt.xticks(rotation=20, ha='right'); ax.legend(); fig.tight_layout(); plt.show()
'''))
        cells.append(cell('code',f'''folder = root / {stage!r}
if (folder/'metrics.csv').exists():
    rows = read(folder/'metrics.csv')
    fig, ax = plt.subplots(figsize=(9,5))
    for r in rows:
        x, y = float(r['inference_seconds']), float(r['restricted_mf_fmax'])
        ax.scatter(x,y); ax.annotate(r['method'].replace('_',' '), (x,y), xytext=(4,5), textcoords='offset points')
    ax.set(xscale='log', xlabel='Batch inference seconds', ylabel='F-max', title={title!r}+' — efficiency')
    fig.tight_layout(); plt.show()
'''))
        cells.append(cell('code',f'''folder = root / {stage!r}
if (folder/'threshold_metrics.csv').exists():
    rows = read(folder/'threshold_metrics.csv')
    fig, ax = plt.subplots(figsize=(7,5))
    for name in dict.fromkeys(r['method'] for r in rows):
        rr = [r for r in rows if r['method']==name]
        ax.plot([float(r['recall']) for r in rr],[float(r['precision']) for r in rr],label=name.replace('_',' '))
    ax.set(xlabel='Protein-averaged recall',ylabel='Protein-averaged precision',xlim=(0,1.02),ylim=(0,1.02)); ax.legend(); fig.tight_layout(); plt.show()
'''))
    if not (out/'make_my_graphs.ipynb').exists():
        atomic_json(out/'make_my_graphs.ipynb',dict(
            cells=cells,
            metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            nbformat=4,
            nbformat_minor=4
        ))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('data/cafa5'))
    p.add_argument('--output',type=Path,default=Path('outputs/full_project'))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--features-only', action='store_true',
                   help='Generate composition/ESM caches without fitting intermediate models')
    p.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    p.add_argument(
        '--mmseqs',
        action='store_true',
        help='Use MMseqs2 similarity grouping AND homology baseline (must already be installed)'
    )
    p.add_argument('--structures',type=Path,default=Path('data/alphafold'))
    p.add_argument(
        '--stages',
        nargs='+',
        choices=['sequence','esm','structure'],
        default=['sequence','esm','structure']
    )
    p.add_argument(
        '--smoke-test',
        action='store_true',
        help='Synthetic test only, separate output directory'
    )
    args=p.parse_args()
    if args.features_only and ('structure' in args.stages or args.smoke_test):
        p.error('--features-only requires sequence and/or esm stages on real data')
    if args.threads<1 or args.repeats<1:
        p.error('Threads and repeats must be positive')
    if args.mmseqs and not shutil.which('mmseqs'):
        p.error('MMseqs2 is not installed')
    args.identity=.4
    args.coverage=.8
    args.esm_model='facebook/esm2_t6_8M_UR50D'
    args.batch_size=4
    args.chunk_length=512
    args.download_model=True
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if args.smoke_test:
        if args.mmseqs or args.stages!=['sequence']:
            p.error('Synthetic tests require --stages sequence only')
        args.data_dir=out/'synthetic_inputs'
        pilot.make_fixture(args.data_dir)
    hashes={f:pilot.sha256(args.data_dir/f) for f in pilot.INPUT_FILES}
    config=dict(
        inputs=hashes,
        seed=args.seed,
        threads=args.threads,
        repeats=args.repeats,
        device=args.device,
        mmseqs=args.mmseqs,
        synthetic=args.smoke_test,
        esm_model=args.esm_model,
        chunk_length=args.chunk_length,
        batch_size=args.batch_size,
        hardware=platform.platform(),
        versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','scikit-learn','matplotlib')}
    )
    config_path=out/'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        p.error('Configuration changed. Use a new --output directory rather than mixing checkpoints.')
    atomic_json(config_path,config)
    ontology=pilot.load_ontology(args.data_dir/'go-basic.obo')
    nodes,_,ancestors,_=ontology
    seq,labels,ids=read_data(args.data_dir,ontology)
    if args.mmseqs:
        groups=pilot.make_groups(ids,seq,out/'groups.csv') if (out/'groups.csv').exists() else cluster(seq,ids,out,args)
    else:
        groups=pilot.make_groups(ids,seq)
    train,val=pilot.grouped_split(ids,groups,args.seed,max_proteins=None)
    pilot.assert_split(train,val,groups,seq)
    assert len(train)+len(val)==len(ids)
    support=Counter(t for i in train for t in labels[i])
    terms=sorted(t for t,c in support.items() if c>=(8 if args.smoke_test else 100))
    columns=pilot.ancestor_columns(terms,ancestors)
    if not terms:
        raise ValueError('No retained GO terms')
    yt=pilot.target_matrix(train,labels,terms)
    yv=pilot.target_matrix(val,labels,terms)
    meta=dict(
        split_type='MMseqs2 heuristic sequence-similarity grouping' if args.mmseqs else 'exact-duplicate groups only',
        synthetic=args.smoke_test,
        eligible=len(ids),
        configuration=config,
        external_validation='not performed'
    )
    atomic_json(out/'summary.json',dict(
        **meta,
        train=len(train),
        validation=len(val),
        retained_terms=len(terms),
        go_ids=terms
    ))
    pilot.write_csv(
        out/'split.csv',
        ['accession','group_id','split'],
        [dict(accession=i,group_id=groups[i],split=s) for s,ii in [('train',train),('validation',val)] for i in ii]
    )
    notebook(out)
    print(f'FULL DATASET: {len(ids):,} eligible, {len(train):,} train, {len(val):,} validation, {len(terms)} labels',flush=True)
    with threadpool_limits(limits=args.threads):
        base=lambda ii:pilot.featurize([seq[p] for p in ii])
        xt,tt=feature_blocks(out,'composition_train',train,base,512)
        xv,tv=feature_blocks(out,'composition_validation',val,base,512)
        def run_stage(stage, methods, tr,va,yt0,yv0,info):
            folder=out/stage
            folder.mkdir(exist_ok=True)
            names=list(methods)
            for name,(classifier,a,b,ft,fv) in methods.items():
                evaluate_method(folder,name,classifier,a,b,yt0,yv0,columns,ft,fv,args)
                publish(folder,names,tr,va,terms,yt0,yv0,info)
        freq=('frequency',None,None,0.,0.)
        comp=('logistic_regression',xt,xv,tt.sum().item(),tv.sum().item())
        if 'sequence' in args.stages and not args.features_only:
            methods={'training_frequency':freq,**{n:(n,xt,xv,tt.sum().item(),tv.sum().item()) for n in ('logistic_regression','random_forest','xgboost','mlp')}}
            run_stage('sequence',methods,train,val,yt,yv,meta)
            if args.mmseqs:
                folder=out/'sequence'
                path=folder/'checkpoints/mmseqs_best_hit.npz'
                if not path.exists():
                    scores,fit,t,hits=homology(train,seq,yt,val,seq,folder,args.threads)
                    pilot.propagate_scores(scores,columns)
                    elapsed=time.perf_counter()-t
                    metrics,curve=pilot.evaluate(yv,scores,np.linspace(0,1,101))
                    row=dict(
                        method='mmseqs_best_hit',
                        **metrics,
                        fit_seconds=fit,
                        training_feature_seconds=0.,
                        inference_seconds=elapsed,
                        inference_feature_seconds=0.,
                        batch_size=len(val),
                        serialized_classifier_bytes='',
                        convergence_warnings='',
                        matched_queries=hits
                    )
                    atomic_npz(
                        path,
                        row=json.dumps(row),
                        curve=json.dumps(curve),
                        scores=scores.astype(np.float32)
                    )
                publish(folder,[*methods,'mmseqs_best_hit'],train,val,terms,yt,yv,meta)
        if 'esm' in args.stages:
            t=time.perf_counter()
            esm=ESM(args)
            setup=time.perf_counter()-t
            print('ESM-2: extracting embeddings for every protein',flush=True)
            et,ett=feature_blocks(out,'esm_train',train,lambda ii:esm([seq[p] for p in ii]))
            ev,evt=feature_blocks(out,'esm_validation',val,lambda ii:esm([seq[p] for p in ii]))
            rev=getattr(esm.model.config,'_commit_hash',None)
            del esm
            if args.features_only:
                print('Composition and ESM feature caches complete:', out.resolve(), flush=True)
                return
            # Same split and settings: reuse exact composition and frequency checkpoints.
            cache=out/'esm'/'checkpoints'
            cache.mkdir(parents=True,exist_ok=True)
            for old,new in [('training_frequency','training_frequency'),('logistic_regression','composition')]:
                source=out/'sequence'/'checkpoints'/(old+'.npz')
                dest=cache/(new+'.npz')
                if source.exists() and not dest.exists():
                    with np.load(source,allow_pickle=False) as z:
                        row=json.loads(str(z['row']))
                        row['method']=new
                        atomic_npz(dest,row=json.dumps(row),curve=str(z['curve']),scores=z['scores'])
            run_stage(
                'esm',
                {
                    'training_frequency':freq,
                    'composition':comp,
                    'esm2':('logistic_regression',et,ev,ett.sum().item(),evt.sum().item())
                },
                train,
                val,
                yt,
                yv,
                dict(
                    **meta,
                    esm_model=args.esm_model,
                    esm_revision=rev,
                    model_setup_seconds=setup,
                    embedding_dim=et.shape[1]
                )
            )
            del et,ev
        if args.features_only:
            print('Composition feature caches complete:', out.resolve(), flush=True)
            return
        if 'structure' in args.stages:
            print('AlphaFold: checking every eligible accession. This can be a very long run; checkpoints are saved.',flush=True)
            usable,st,availability,bulk_seconds=acquire_structures(out,seq,train+val,args.structures,args.data_dir)
            ti=[i for i,p in enumerate(train) if p in usable]
            vi=[i for i,p in enumerate(val) if p in usable]
            tr=[train[i] for i in ti]
            va=[val[i] for i in vi]
            if not tr or not va:
                raise RuntimeError('No usable structures in one partition; see structure_availability.csv')
            a=np.stack([usable[p] for p in tr])
            b=np.stack([usable[p] for p in va])
            ft=sum(st[p] for p in tr)
            fv=sum(st[p] for p in va)
            ca=xt[ti]
            cb=xv[vi]
            ct=tt[ti].sum().item()
            cv=tv[vi].sum().item()
            run_stage(
                'structure',
                {
                    'training_frequency':freq,
                    'composition':('logistic_regression',ca,cb,ct,cv),
                    'structure':('logistic_regression',a,b,ft,fv),
                    'composition_plus_structure':(
                        'logistic_regression',
                        np.column_stack([ca,a]),
                        np.column_stack([cb,b]),
                        ct+ft,
                        cv+fv
                    )
                },
                tr,
                va,
                yt[ti],
                yv[vi],
                dict(
                    **meta,
                    checked_candidates=len(availability),
                    status_counts=dict(Counter(r['status'] for r in availability)),
                    structure_acquisition_seconds=sum(r['acquisition_seconds'] for r in availability)+bulk_seconds,
                    bulk_archive_wall_seconds=bulk_seconds,
                    structure_features=15
                )
            )
    print('Finished requested stages. Results and editable notebook:',out.resolve(),flush=True)

if __name__=='__main__':
    main()
