#!/usr/bin/env python3
"""
Encoder transfer versus prototype bridging for the main-paper ablation.

每个 seed 比较四种方法:
  1. ISAR-only (scratch train)
  2. HRRP encoder pretrain → ISAR finetune
  3. RAGA-PB LPT (scratch encoder + prototype bridge)
  4. HRRP encoder pretrain + RAGA-PB LPT

HRRP pretrain 使用 Phi-Holdout-FS 协议 (support=train, query=unused).
"""

import os, sys, time, copy, json, yaml
import numpy as np, pandas as pd
import torch, torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as PygLoader
from datetime import datetime

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, "scripts"))
from models.raga.gine_encoder import GINEEncoder
from models.raga.proto_head import ProtoClassifier
from models.raga.raga_pb import HRRPSourcePrototypeBank
from episodes.episode_sampler import EpisodeSampler

ISAR_GD = os.path.join(PROJ, "data/processed/raga/graphs/isar")
ISAR_IDX = os.path.join(PROJ, "data/processed/raga/graphs/isar_graph_index.parquet")
HRRP_GD = os.path.join(PROJ, "data/processed/raga/graphs/hrrp")
HRRP_IDX = os.path.join(PROJ, "data/processed/raga/graphs/hrrp_graph_index.parquet")
RUNS_DIR = os.path.join(PROJ, "outputs/raga_pb/runs")
os.makedirs(RUNS_DIR, exist_ok=True)

RATIO = 0.05; K_SHOT = 1
N_WAY, Q_QUERY = 5, 10
TRAIN_EPS = 3000; VAL_EPS, TEST_EPS = 40, 100
ALPHA = 0.3 * 1.0 / (K_SHOT + 1.0)


class LinearLPT(nn.Module):
    def __init__(self, d=128): super().__init__(); self.W = nn.Linear(d, d, bias=False)
    def forward(self, x): return F.normalize(self.W(x), dim=-1)


def build_split(ii, ratio, seed):
    ti = ii[ii["hard_split"] == "train"]
    if ratio >= 1.0: return ti, set(np.where(ii["hard_split"].values == "train")[0].tolist())
    cls = sorted(ti["class_name"].unique()); tgt = max(len(cls), int(ratio*len(ti)))
    pc = tgt//len(cls); parts=[ti[ti["class_name"]==c].sample(min(pc,len(ti[ti["class_name"]==c])),random_state=seed) for c in cls]
    r = pd.concat(parts); return r, set(r.index.tolist())


def preload_graphs(idx_df, gd):
    c={}
    for i,row in idx_df.iterrows(): c[i]=torch.load(os.path.join(gd,f"{row['sample_id']}.pt"),weights_only=False)
    return c


def train_encoder(cache, ii, dev, samp_tr, samp_va, train_eps, val_eps, init_state=None):
    enc = GINEEncoder().to(dev)
    if init_state: enc.load_state_dict(init_state)
    pro = ProtoClassifier().to(dev)
    opt = torch.optim.AdamW(list(enc.parameters())+list(pro.parameters()), lr=1e-3, weight_decay=1e-4)
    bv, bs, ls = 0, None, None
    for step in range(train_eps):
        enc.train(); opt.zero_grad()
        si,qi,_=samp_tr.sample(N_WAY,K_SHOT,Q_QUERY)
        sg=[cache[i].to(dev) for i in si]; qg=[cache[i].to(dev) for i in qi]
        sc=[ii.loc[i,"class_name"] for i in si]; ch=sorted(set(sc)); cm={c:i for i,c in enumerate(ch)}
        sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
        qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc]).to(dev)
        try: b=next(iter(PygLoader(sg+qg,batch_size=len(sg+qg),shuffle=False)))
        except: continue
        z,_=enc(b); lo,_=pro(z[:len(sg)],sl,len(ch),z[len(sg):])
        nn.CrossEntropyLoss()(lo,ql).backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(),5.0); opt.step()
        if (step+1)%400==0 or step==train_eps-1:
            enc.eval(); va=0
            for _ in range(val_eps):
                si2,qi2,_=samp_va.sample(N_WAY,K_SHOT,Q_QUERY)
                sg2=[cache[i].to(dev) for i in si2]; qg2=[cache[i].to(dev) for i in qi2]
                sc2=[ii.loc[i,"class_name"] for i in si2]; ch2=sorted(set(sc2)); cm2={c:i for i,c in enumerate(ch2)}
                sl2=torch.tensor([cm2[c] for c in sc2],dtype=torch.long).to(dev)
                qc2=[ii.loc[i,"class_name"] for i in qi2]; ql2=torch.tensor([cm2[c] for c in qc2])
                with torch.no_grad():
                    b2=next(iter(PygLoader(sg2+qg2,batch_size=len(sg2+qg2),shuffle=False)))
                    z2,_=enc(b2); lo2,_=pro(z2[:len(sg2)],sl2,len(ch2),z2[len(sg2):])
                    va+=(lo2.argmax(-1).cpu()==ql2).float().mean().item()
            va/=val_eps
            if va>bv: bv=va; bs=copy.deepcopy(enc.state_dict())
            if step==train_eps-1: ls=copy.deepcopy(enc.state_dict())
    enc.load_state_dict(bs); return enc, bv, bs, ls


def build_eval_cache_and_eval(enc, isar_cache, ii, dev, te_samp, lpt, p_h_dict, p_i_dict, alpha, n_eps):
    enc.eval(); lpt.eval()
    cache={"episodes":[],"alpha_default":alpha,"k_shot":K_SHOT,"normalization":"l2","classifier":"cosine"}
    accs_iso=[]; accs_pb=[]; corr=0; brok=0
    with torch.no_grad():
        for ep_i in range(n_eps):
            si,qi,_=te_samp.sample(N_WAY,K_SHOT,Q_QUERY)
            sg=[isar_cache[i].to(dev) for i in si]; qg=[isar_cache[i].to(dev) for i in qi]
            sc=[ii.loc[i,"class_name"] for i in si]; ch=sorted(set(sc)); cm={c:i for i,c in enumerate(ch)}
            sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
            qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc])
            b=next(iter(PygLoader(sg+qg,batch_size=len(sg+qg),shuffle=False)))
            z,_=enc(b); z_s=F.normalize(z[:len(sg)],dim=-1); z_q=F.normalize(z[len(sg):],dim=-1)
            nw=len(ch)
            ps=torch.zeros(nw,128,device=dev); pp=torch.zeros(nw,128,device=dev)
            for k in range(nw):
                mk=sl==k; ps[k]=F.normalize(z_s[mk].mean(dim=0,keepdim=True),dim=-1)
                cn=ch[k]
                pp[k]=F.normalize(lpt(p_h_dict[cn].unsqueeze(0).to(dev)).squeeze(0),dim=-1) if cn in p_h_dict else ps[k]
            li=torch.mm(z_q,ps.T)
            fu=torch.stack([F.normalize((1-alpha)*ps[k]+alpha*pp[k],dim=-1) for k in range(nw)])
            lp=torch.mm(z_q,fu.T)
            accs_iso.append((li.argmax(-1).cpu()==ql).float().mean().item())
            accs_pb.append((lp.argmax(-1).cpu()==ql).float().mean().item())
            pb=li.argmax(-1).cpu(); pa=lp.argmax(-1).cpu()
            for qi in range(len(ql)):
                cbi=(pb[qi]==ql[qi]).item(); cai=(pa[qi]==ql[qi]).item()
                if not cbi and cai: corr+=1
                elif cbi and not cai: brok+=1
            cache["episodes"].append({"episode_id":ep_i,"class_ids":ch,"query_embeddings":z_q.cpu(),
                "query_labels":ql.cpu(),"support_prototypes":ps.cpu(),
                "translated_hrrp_priors":pp.cpu(),
                "support_sample_ids":[int(x) for x in np.atleast_1d(si)],
                "query_sample_ids":[int(x) for x in np.atleast_1d(qi)]})
    return cache, accs_iso, accs_pb, corr, brok


def train_lpt_and_eval(enc, isar_cache, ii, dev, te_samp, hspb, classes_all, p_h_dict, isar_train_idx, run_dir_prefix, method_label):
    """训练 LPT、构建 eval_cache、评估 ISAR-only + RAGA-PB。"""
    # Build ISAR prototypes
    p_i_dict={}
    enc.eval()
    with torch.no_grad():
        for cn in classes_all:
            if cn not in isar_train_idx["class_name"].values: continue
            cr=isar_train_idx[isar_train_idx["class_name"]==cn]; embs=[]
            for i in cr.index:
                if i not in isar_cache: continue
                g=isar_cache[i].to(dev); z,_=enc(next(iter(PygLoader([g],batch_size=1,shuffle=False))))
                embs.append(F.normalize(z,dim=-1))
            if embs: p_i_dict[cn]=F.normalize(torch.cat(embs,dim=0).mean(dim=0,keepdim=True),dim=-1).squeeze(0)

    # Train LPT
    tcl=[c for c in classes_all if c in p_i_dict]
    ph=torch.stack([p_h_dict[c] for c in tcl]); pi=torch.stack([p_i_dict[c] for c in tcl])
    lpt=LinearLPT().to(dev); lpt.train()
    opt=torch.optim.AdamW(lpt.parameters(),lr=1e-3)
    for ep in range(500): opt.zero_grad(); loss=(1-F.cosine_similarity(lpt(ph.to(dev)),pi.to(dev))).mean(); loss.backward(); opt.step()
    lpt.eval()

    # Eval
    cache, accs_iso, accs_pb, corr, brok = build_eval_cache_and_eval(
        enc, isar_cache, ii, dev, te_samp, lpt, p_h_dict, p_i_dict, ALPHA, TEST_EPS)
    # Shuffle eval from cache
    accs_shuf=[]
    rng=np.random.RandomState(9999)
    for ep in cache["episodes"]:
        ql=ep["query_labels"]; z_q=F.normalize(ep["query_embeddings"],dim=-1)
        ps=F.normalize(ep["support_prototypes"],dim=-1); pp=F.normalize(ep["translated_hrrp_priors"],dim=-1)
        nw=ps.size(0); perm=list(range(nw)); rng.shuffle(perm); pp=pp[perm]
        fu=torch.stack([F.normalize((1-ALPHA)*ps[k]+ALPHA*pp[k],dim=-1) for k in range(nw)])
        accs_shuf.append((torch.mm(z_q,fu.T).argmax(-1)==ql).float().mean().item())

    iso_mean=float(np.mean(accs_iso)); pb_mean=float(np.mean(accs_pb)); sh_mean=float(np.mean(accs_shuf))
    print(f"  {method_label}: ISO={iso_mean:.2%} PB={pb_mean:.2%} (Δ={pb_mean-iso_mean:+.2%}) Shuf={sh_mean:.2%}")

    # Save
    rd=run_dir_prefix+f"_{method_label.replace(' ','_')}"
    os.makedirs(rd,exist_ok=True)
    torch.save(cache,os.path.join(rd,"eval_cache.pt"))
    torch.save(lpt.state_dict(),os.path.join(rd,"lpt.pt"))
    return {"ISAR-only":iso_mean,"RAGA-PB":pb_mean,"Eval-Shuffle":sh_mean,"run_dir":rd}


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=str,default="0,1,2")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--run-tag",type=str,default="")
    args=p.parse_args()
    dev=torch.device(args.device if torch.cuda.is_available() else "cpu")
    seeds=[int(s) for s in args.seeds.split(",")]
    tag=args.run_tag or f"p5c_{datetime.now().strftime('%Y%m%d_%H%M')}"
    print(f"Encoder transfer evaluation: seeds={seeds} dev={dev} tag={tag}")

    # Shared
    hspb=HRRPSourcePrototypeBank(); hspb.load(os.path.join(PROJ,"reports/raga/experiments/stage3","hspb_pb.pt"))
    ca=hspb.class_names; p_h_dict={c:hspb.prototypes[c] for c in ca}

    ii=pd.read_parquet(ISAR_IDX); ii=ii[ii["graph_valid"]]
    isar_cache=preload_graphs(ii,ISAR_GD)

    # HRRP data (loaded once)
    hi=pd.read_parquet(HRRP_IDX); hi=hi[hi["graph_valid"]]
    hrrp_train=hi[hi["hard_split"]=="train"]
    print(f"HRRP train: {len(hrrp_train)} graphs, ISAR: {len(isar_cache)} graphs")
    # Load HRRP train only (Random-FS only needs train split)
    hrrp_train = hi[hi["hard_split"]=="train"]
    hrrp_cache={}
    for i,row in hrrp_train.iterrows():
        hrrp_cache[i]=torch.load(os.path.join(HRRP_GD,f"{row['sample_id']}.pt"),weights_only=False)
    print(f"HRRP cache: {len(hrrp_cache)} graphs (train split)")

    results=[]
    for seed in seeds:
        print(f"\n{'='*50}\nSeed {seed}\n{'='*50}")
        t0=time.time()
        ss=seed*100+42
        subset,allowed=build_split(ii,RATIO,ss); isar_train_idx=ii.loc[list(allowed)]
        pool=len(isar_train_idx)
        print(f"  5% subset: {pool} graphs")

        # Samplers
        isar_tr=EpisodeSampler(ii,"phi_holdout",support_split="train",query_split="unused",
                                seed=seed,allowed_train_indices=allowed)
        isar_va=EpisodeSampler(ii,"phi_holdout",support_split="train",query_split="unused",seed=seed+500)
        isar_te=EpisodeSampler(ii,"phi_holdout",support_split="train",query_split="unused",seed=seed+1000)

        # ---- Method 1+3: Scratch ISAR encoder ----
        print("  [Scratch] Training ISAR encoder...")
        enc_scr,bv_scr,bs_scr,ls_scr=train_encoder(isar_cache,ii,dev,isar_tr,isar_va,TRAIN_EPS,VAL_EPS)
        rd_base=os.path.join(RUNS_DIR,f"p5c_seed{seed}_{tag}")

        # Method 1: ISAR-only
        iso_accs=evaluate_isar_only(enc_scr,isar_cache,ii,dev,isar_te,TEST_EPS)

        # Method 3: RAGA-PB LPT (scratch encoder)
        print("  [Scratch] RAGA-PB LPT...")
        r3=train_lpt_and_eval(enc_scr,isar_cache,ii,dev,isar_te,hspb,ca,p_h_dict,isar_train_idx,rd_base,"scratch")

        torch.save(bs_scr,os.path.join(rd_base+"_scratch","enc_isar_best.pt"))
        results.append({"seed":seed,"method":"ISAR-only scratch","mean_acc":float(np.mean(iso_accs)),"pool":pool})
        results.append({"seed":seed,"method":"RAGA-PB scratch","mean_acc":r3["RAGA-PB"],"pool":pool})

        # ---- Method 2+4: HRRP pretrain → ISAR finetune ----
        print("  [HRRP] Training HRRP encoder (Random-FS on train)...")
        hrrp_tr=EpisodeSampler(hi,"random",support_split="train",seed=seed)
        hrrp_va=EpisodeSampler(hi,"random",support_split="train",seed=seed+500)
        enc_hrrp,bv_hr,bs_hr,ls_hr=train_encoder(hrrp_cache,hi,dev,hrrp_tr,hrrp_va,TRAIN_EPS,VAL_EPS)

        # Finetune on ISAR
        print("  [Finetune] HRRP→ISAR finetune...")
        enc_ft,bv_ft,bs_ft,ls_ft=train_encoder(isar_cache,ii,dev,isar_tr,isar_va,TRAIN_EPS,VAL_EPS,init_state=bs_hr)

        # Method 2: ISAR-only eval on finetuned encoder
        iso_ft=evaluate_isar_only(enc_ft,isar_cache,ii,dev,isar_te,TEST_EPS)

        # Method 4: RAGA-PB on finetuned encoder
        print("  [Finetune] RAGA-PB LPT...")
        r4=train_lpt_and_eval(enc_ft,isar_cache,ii,dev,isar_te,hspb,ca,p_h_dict,isar_train_idx,rd_base,"finetune")

        torch.save(bs_hr,os.path.join(rd_base+"_finetune","hrrp_pretrain_best.pt"))
        torch.save(bs_ft,os.path.join(rd_base+"_finetune","enc_isar_best.pt"))
        results.append({"seed":seed,"method":"HRRP pretrain→ISAR","mean_acc":float(np.mean(iso_ft)),"pool":pool})
        results.append({"seed":seed,"method":"Pretrain+RAGA-PB","mean_acc":r4["RAGA-PB"],"pool":pool})

        print(f"  Seed {seed} done in {(time.time()-t0)/60:.1f}min")
        del enc_scr,enc_ft,enc_hrrp

    # Summary
    print(f"\n{'='*60}\nENCODER TRANSFER SUMMARY\n{'='*60}")
    rdf=pd.DataFrame(results)
    for m in rdf["method"].unique():
        sub=rdf[rdf["method"]==m]
        print(f"  {m}: {sub['mean_acc'].mean():.2%}±{sub['mean_acc'].std():.2%}")
    rdf.to_csv(os.path.join(PROJ,"reports/raga/raw/p5_encoder_transfer_per_seed.csv"),index=False)
    t5=os.path.join(PROJ,"reports/raga/tables/table5_encoder_transfer_vs_prototype_bridge.csv")
    t5df=rdf.groupby("method").agg(mean_acc=("mean_acc","mean"),std_acc=("mean_acc","std"),n_seeds=("seed","count")).reset_index()
    t5df["ratio"]=RATIO; t5df["shot"]=K_SHOT
    t5df.to_csv(t5,index=False)
    print(f"\nResults: {t5}")


def evaluate_isar_only(enc,isar_cache,ii,dev,te_samp,n_eps):
    enc.eval(); pro=ProtoClassifier().to(dev); accs=[]
    with torch.no_grad():
        for _ in range(n_eps):
            si,qi,_=te_samp.sample(N_WAY,K_SHOT,Q_QUERY)
            sg=[isar_cache[i].to(dev) for i in si]; qg=[isar_cache[i].to(dev) for i in qi]
            sc=[ii.loc[i,"class_name"] for i in si]; ch=sorted(set(sc)); cm={c:i for i,c in enumerate(ch)}
            sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
            qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc])
            b=next(iter(PygLoader(sg+qg,batch_size=len(sg+qg),shuffle=False)))
            z,_=enc(b); lo,_=pro(z[:len(sg)],sl,len(ch),z[len(sg):])
            accs.append((lo.argmax(-1).cpu()==ql).float().mean().item())
    return accs


if __name__=="__main__":
    main()
