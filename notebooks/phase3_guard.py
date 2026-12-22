"""DA-Pro Phase 3.3F / 3.4. Keep artifacts local. Only score_once joins E6 labels."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, auc)
from threadpoolctl import threadpool_limits

from src.data_io import find_jsonl_file, open_jsonl, first_nonempty
from src.cleaning import clean_review_dataframe, clean_review_text, convert_timestamp
from src.features import engineer_review_features
from src.project_paths import load_local_settings

# The uploaded run counted zero blank, invalid or non-object review lines.
ROWS = {"Musical_Instruments": 3017439, "Video_Games": 4624615}
K = 40_000
TRAIN, VALID, TEST = 56_000, 12_001, 11_999
E1_SIZES = {"train":56000, "validation":11998, "test":12002}
N_PER_CATEGORY = 6000
BASE_SEED = 42
NEW_SEED = 165049
BOOT = 2000
CID = "hurdle_oof_tuned::text_only"
PROTOCOL = "E5_age_balanced_joint_disjoint"
P_COUNT, P_FLAG = .62, .13
TEXT = {"cleaned_text", "text_char_count", "text_word_count", "text_sentence_count",
        "non_ascii_ratio", "exclamation_count", "question_count", "uppercase_ratio",
        "log1p_text_word_count", "title_body_length_ratio", "review_text_available"}
NEW = "E6_new_reviewers_and_products"
PACKAGE = Path(__file__).resolve().parent
PLAN = dict(target="helpful_vote", context="retrospective snapshot, cold-start",
            population=NEW, primary="hurdle", primary_metric="MAE", count_gate=P_COUNT,
            detection_gate=P_FLAG, detection_objective="training OOF F2",
            secondary=["median", "one_at_050", "one_at_gate", "flag_all"],
            subgroups=["category","historical publication quintile","length below or above 100 words","vote band"],
            refit="E5 train and eligible validation only, positive-only stage 2, q95 scale",
            sample_per_category=N_PER_CATEGORY, seed=NEW_SEED, resamples=BOOT,
            bootstrap="paired connected components, conditional on fitted models",
            no_model_selection_after_scoring=True)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)

def now():
    return datetime.now(timezone.utc).isoformat()

def versions():
    return dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, joblib=joblib.__version__)

def resolve_local(root, old):
    p = Path(root) / PureWindowsPath(str(old)).name
    require(p.is_dir(), f"Missing recorded directory {p}. Restore the corresponding local outputs.")
    return p

def locations(project):
    project = Path(project).resolve()
    cfg = load_local_settings(project)
    require(list(cfg.categories)==list(ROWS) and cfg.seed==BASE_SEED and cfg.sample_size_per_category==K,
            "The category order, sample size or seed differs from the original project.")
    runs = Path(cfg.output_root).resolve()/"phase3_runs"
    lock = project/".phase3_e6"
    return cfg, runs, lock

def sources(project):
    cfg, runs, lock = locations(project)
    ptr = runs/"v2_thresholds.json"
    require(ptr.is_file(), "Run the corrected Phase 3.3E from this package first.")
    hand = read(ptr)
    e = resolve_local(runs, hand["directory"])
    manifest = e/"phase3_3E_dual_objective_threshold_manifest.json"
    require(sha(manifest)==hand["sha256"], "Threshold manifest changed after handoff.")
    m = read(manifest)
    require(m["protocol"]==PROTOCOL and m["candidate_id"]==CID and m["target"]=="helpful_vote"
            and m["test_partition"]["test_rows_used"]==0 and m["test_partition"]["test_target_selected_or_scored"] is False
            and m["positive_review_detection"]["validation_used_for_threshold_selection"] is False,
            "Threshold provenance failed.")
    require(m["count_prediction"]["decision_threshold"]==P_COUNT and
            m["positive_review_detection"]["decision_threshold"]==P_FLAG,
            "Thresholds differ from the audited study. Review the rebuild before locking.")
    c = resolve_local(runs, m["source_runs"]["phase3_1C"])
    f = resolve_local(runs, m["source_runs"]["phase3_3"])
    files = {
        "phase3_1C_split_manifest": c/"phase3_1C_split_manifest_TARGET_FREE.csv",
        "phase3_1C_run": c/"phase3_1C_run_manifest.json",
        "phase3_1C_exclusions": c/"phase3_1C_validation_duplicate_exclusions_TARGET_FREE.csv",
        "phase3_3_selection_record": f/"phase3_3_selection_and_run_manifest.json",
        "phase3_3_training_oof_predictions": f/"training_oof_selected_predictions.csv",
        "phase3_3_validation_predictions": f/"validation_candidate_predictions.csv",
        "phase3_3_selected_model_bundle": f/"models"/"hurdle_oof_tuned__text_only.joblib",
        "phase3_3E_detection_export": e/"validation_detection_predictions_sample_ids_only.csv",
    }
    for key,p in files.items():
        require(sha(p)==m["source_hashes"][key], f"Source changed since 3.3E ({key}).")
    rec, spec = read(files["phase3_1C_run"]), read(files["phase3_3_selection_record"])
    require(spec["protocol"]==PROTOCOL and spec["test_target_selected_or_scored"] is False
            and spec["test_features_constructed"] is False and rec["test_target_selected_or_scored"] is False
            and resolve_local(runs,spec["source_runs"]["phase3_1C"])==c
            and spec["source_hashes"]["split_manifest"]==m["source_hashes"]["phase3_1C_split_manifest"]
            and rec["seed"]==BASE_SEED and rec["categories"]==list(ROWS)
            and rec["sample_size_per_category"]==K, "Inconsistent source records.")
    ab = resolve_local(runs, rec["phase3_1A_B_source_dir"])
    files["E1_E4"] = ab/"phase3_1A_split_manifest_TARGET_FREE.csv"
    files["3.3E"] = manifest
    files["handoff"] = ptr
    files["settings"] = Path(project)/"config"/"local_settings.json"
    for name in ["project_paths","data_io","cleaning","features"]:
        files[name] = Path(project)/"src"/(name+".py")
        require(Path(sys.modules["src."+name].__file__).resolve()==files[name].resolve(),
                "Wrong src package imported. Restart in the correct project.")
    files["guard"] = Path(__file__).resolve()
    return cfg, files, lock

def check_y(y):
    y = np.asarray(y, dtype=float)
    require(np.isfinite(y).all() and (y>=0).all() and (y==np.floor(y)).all(), "Invalid vote count.")
    return y

def one_table(frame, name, ids):
    t = frame.loc[frame.candidate_id.eq(name)].set_index("sample_row_id",verify_integrity=True)
    require(set(t.index)==set(ids), f"Coverage failed for {name}.")
    return t.loc[ids]

def audit(project):
    cfg, files, lock = sources(project)
    initial_hashes = {k:sha(p) for k,p in files.items()}
    sl = pd.read_csv(files["phase3_1C_split_manifest"]).set_index("sample_row_id",verify_integrity=True).sort_index()
    require(sl.protocol.eq(PROTOCOL).all() and list(sl.index)==list(range(K*len(ROWS))) and
            sl.split.value_counts().to_dict()==dict(train=TRAIN,validation=VALID,test=TEST)
            and not sl.fold_id.isna().any() and sl.groupby("fold_id").split.nunique().eq(1).all(),
            "Invalid E5 membership or different study split.")
    require(pd.read_csv(files["phase3_1C_exclusions"]).empty,"Expected zero validation exclusions in this study.")
    old = pd.read_csv(files["E1_E4"],usecols=["sample_row_id","protocol","split"])
    e1 = old.loc[old.protocol.eq("E1_chronological")].set_index("sample_row_id",verify_integrity=True)
    require(set(e1.index)==set(sl.index) and e1.split.value_counts().to_dict()==E1_SIZES, "Unexpected E1 IDs.")
    sl["E1"] = e1.split
    cross = pd.crosstab(sl.E1.rename("E1"),sl.split.rename("E5"))
    test = sl.index[sl.split.eq("test")]
    exposure = old.loc[old.sample_row_id.isin(test) & old.split.isin(["train","validation"])]
    seen = exposure.groupby("protocol").sample_row_id.nunique().rename("E5_test_in_earlier_development").to_frame()
    seen.loc["union",seen.columns[0]] = exposure.sample_row_id.nunique()
    seen["fraction"] = seen.iloc[:,0]/len(test)
    ti, vi = [sl.index[sl.split.eq(k)] for k in ["train","validation"]]
    o = one_table(pd.read_csv(files["phase3_3_training_oof_predictions"]),CID,ti)
    va = pd.read_csv(files["phase3_3_validation_predictions"])
    v = one_table(va,CID,vi)
    require(o.outer_fold.nunique()==4 and o.outer_fold.notna().all()
            and o.groupby(sl.loc[ti,"fold_id"]).outer_fold.nunique().eq(1).all(), "Invalid OOF grouping.")
    for t in (o,v):
        check_y(t.y_true)
        require(t.p_positive.between(0,1).all() and t.threshold.eq(P_COUNT).all()
                and np.isfinite(t.prediction).all() and t.prediction.ge(0).all()
                and t.prediction.gt(0).equals(t.p_positive.ge(P_COUNT)), "Invalid gate or prediction.")
    alternatives = {}
    for kind in ["structured_only","multimodal"]:
        alt = one_table(va,"hurdle_oof_tuned::"+kind,vi)
        require(np.array_equal(alt.y_true,v.y_true) and np.isfinite(alt.prediction).all() and
                alt.prediction.ge(0).all(), "Comparison changed rows, targets or failed.")
        alternatives[kind] = alt.prediction.to_numpy()
    ablations = []
    for split,t in [("training OOF",o),("validation",v)]:
        for name,pred in count_models(t.p_positive,t.prediction,np.median(o.y_true)).items():
            ablations.append(dict(split=split,model=name,**count_stats(t.y_true,pred)))
    require(initial_hashes=={k:sha(p) for k,p in files.items()},"An input changed during audit.")
    return dict(files=files, cfg=cfg, lock=lock, sl=sl, train=o, validation=v, cross=cross,
                exposure=seen, alternatives=alternatives, ablations=pd.DataFrame(ablations),
                hashes=initial_hashes)

def count_models(prob,pred,median):
    p = np.asarray(prob)
    return dict(hurdle=np.asarray(pred), median=np.full(len(p),median),
                one_at_050=(p>=.50).astype(float), one_at_gate=(p>=P_COUNT).astype(float))

def count_stats(y,pred):
    y, pred = np.asarray(y,float),np.asarray(pred,float)
    diff = pred-y
    mse = np.mean(diff**2)
    return dict(n=len(y),MAE=np.abs(diff).mean(),RMSE=np.sqrt(mse),
                RMSLE=np.sqrt(np.mean((np.log1p(y)-np.log1p(pred))**2)),
                R2=1-mse/np.var(y) if np.ptp(y)>0 else np.nan,
                mean_actual=y.mean(),mean_prediction=pred.mean(),bias=diff.mean())

def detection(y,p,cut):
    a,b = np.asarray(y)>0,np.asarray(p)>=cut
    tp,fp,fn,tn = [int(x.sum()) for x in (a&b,~a&b,a&~b,~a&~b)]
    def ratio(m,n):
        return m/n if n else np.nan
    return dict(threshold=cut,n=len(a),TP=tp,FP=fp,FN=fn,TN=tn,flagged=b.mean(),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                F1=ratio(2*tp,2*tp+fn+fp),F2=ratio(5*tp,5*tp+4*fn+fp))

def component_ids(frame, scoped=False):
    # Connected through a shared reviewer or product. E6 includes child and parent aliases.
    parent = list(range(len(frame)))
    owner = {}
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i,r in enumerate(frame.to_dict("records")):
        prod = [("p",r["dataset_category"],r["_join_key"])] if scoped else [("p",p) for p in products(r)]
        for node in [("u",r["user_id"]),*prod]:
            j = owner.setdefault(node,i)
            parent[root(j)] = root(i)
    return np.unique([root(i) for i in range(len(frame))],return_inverse=True)[1]

def paired(y,models,groups):
    # Sum errors by cluster, resample entire clusters, recompute the ratio each time.
    _,g = np.unique(groups,return_inverse=True)
    n = np.bincount(g)
    err = np.column_stack([np.bincount(g,weights=np.abs(y-v)) for v in models.values()])
    if len(n)<2:
        return pd.DataFrame()
    rng = np.random.default_rng(55019)
    z = np.empty((BOOT,len(models)))
    for i in range(BOOT):
        idx = rng.integers(len(n),size=len(n))
        z[i] = err[idx].sum(0)/n[idx].sum()
    m = err.sum(0)/n.sum()
    result = []
    for j,key in enumerate(models):
        low,high = np.quantile(z[:,j],[.025,.975])
        dl,dh = np.quantile(z[:,j]-z[:,0],[.025,.975])
        result.append(dict(model=key,clusters=len(n),largest_cluster=int(n.max()),
                           MAE=m[j],low=low,high=high,minus_hurdle=m[j]-m[0],
                           delta_low=dl,delta_high=dh,draws=BOOT))
    return pd.DataFrame(result)

def reports(y,p,pred,median,metadata,extras=None):
    y,p = check_y(y),np.asarray(p,float)
    models = count_models(p,pred,median)
    models.update(extras or {})
    counts, flags, intervals, ranking = [], [], [], []
    masks = {"all":np.ones(len(y),bool)}
    for col in ["dataset_category","age_bin","length_band"]:
        for value in metadata[col].unique():
            masks[str(value)] = metadata[col].eq(value).to_numpy()
    for name,mask in masks.items():
        yy,pp = y[mask],p[mask]
        sub = {k:v[mask] for k,v in models.items()}
        for k,v in sub.items():
            counts.append(dict(group=name,model=k,**count_stats(yy,v)))
        for k,cut in [("count_gate",P_COUNT),("F2_flag",P_FLAG),("flag_all",0.)]:
            flags.append(dict(group=name,rule=k,**detection(yy,pp,cut)))
        truth = yy>0
        ap = roc = area = np.nan
        if truth.any() and (~truth).any():
            ap,roc = average_precision_score(truth,pp),roc_auc_score(truth,pp)
            pr,rc,_ = precision_recall_curve(truth,pp)
            area = auc(rc,pr)
        ranking.append(dict(group=name,positive_rate=truth.mean(),average_precision=ap,
                            trapezoidal_PR_AUC=area,ROC_AUC=roc,Brier=np.mean((truth-pp)**2)))
        if name=="all" or name in ROWS:
            intervals.append(paired(yy,sub,metadata.loc[mask,"component"]).assign(group=name))
    for label,mask in [("zero",y==0),("one",y==1),("2_to_9",(y>=2)&(y<10)),
                       ("10_to_49",(y>=10)&(y<50)),("50_plus",y>=50)]:
        if mask.any():
            for k,v in models.items():
                counts.append(dict(group=label,model=k,**count_stats(y[mask],v[mask])))
    return dict(counts=pd.DataFrame(counts),decisions=pd.DataFrame(flags),
                ranking=pd.DataFrame(ranking),paired_MAE=pd.concat(intervals,ignore_index=True))

def raw_paths(cfg):
    files = {}
    for cat in ROWS:
        path = find_jsonl_file(cat,cfg.search_roots,manual_path=cfg.review_paths.get(cat))
        if path is None:
            raise FileNotFoundError(f"Original full {cat}.jsonl or .jsonl.gz required. Check config/local_settings.json.")
        files[cat] = path.resolve()
    require(len(set(files.values()))==len(ROWS),"Two categories point to the same file.")
    return files

def reservoir_lines(n):
    # Same draw sequence and final slot order as src.data_io.reservoir_jsonl.
    rng = random.Random(BASE_SEED)
    lines = list(range(1,K+1))
    for line in range(K+1,n+1):
        j = rng.randrange(line)
        if j<K:
            lines[j]=line
    return lines

def products(r):
    return {p for key in ["parent_asin","asin"] if (p:=first_nonempty(r,[key]))}

def project_row(r,cat,number):
    a = {k:r.get(k) for k in ("parent_asin","asin","title","text","timestamp")}
    a.update(dataset_category=cat,source_line=number,user_id=first_nonempty(r,["user_id"]),
             _join_key=first_nonempty(r,["parent_asin","asin"]))
    return a

def signature(row):
    # Body only, so changing a title does not defeat the long-copy filter.
    body = clean_review_text(str(row.get("text") or "")).casefold()
    words = re.findall(r"\w+",body)
    if len(words)>=20:
        return hashlib.sha256(" ".join(words).encode("utf-8")).digest()
    return None

def row_digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()

def recover(a,paths):
    """Select labels only on the already audited development positions."""
    sl = a["sl"]
    prior, labels = [], {}
    for cat,n in ROWS.items():
        positions = {line:slot for slot,line in enumerate(reservoir_lines(n))}
        require(len(positions)==K,"Invalid reservoir.")
        slots = [None]*K
        with open_jsonl(paths[cat]) as f:
            last = 0
            for number,line in enumerate(f,1):
                last = number
                if number not in positions:
                    continue
                slot = positions[number]
                idx = len(prior)+slot
                row = json.loads(line)
                slots[slot] = project_row(row,cat,number)
                if sl.at[idx,"split"] in ("train","validation"):
                    labels[idx] = row["helpful_vote"]
            require(last==n and all(slots), f"{cat} physical line count or sampling mismatch.")
        prior.extend(slots)
    raw = pd.DataFrame(prior)
    require(raw.dataset_category.equals(sl.dataset_category) and raw[["user_id","_join_key"]].notna().all().all(),
            "Raw sample identifiers or categories disagree with the split.")
    ts = convert_timestamp(raw.timestamp)
    require(ts.notna().all(),"Missing historical dates.")
    ages, edges = pd.qcut(ts.astype("int64"),5,labels=False,retbins=True)
    require(("age_Q"+(ages+1).astype(str)).equals(sl.age_bin),"Historical time quintiles disagree with E5.")
    for left,right in [("train","validation"),("validation","test")]:
        require(ts[sl.E1.eq(left)].max()<ts[sl.E1.eq(right)].min(),"E1 chronology mismatch.")
    raw["component"] = component_ids(raw,scoped=True)
    require(raw.component.nunique()==read(a["files"]["phase3_1C_run"])["connected_components"]
            and sl.groupby(raw.component).fold_id.nunique().eq(1).all(),
            "Reviewer/product component count or group isolation failed.")
    y = pd.Series(labels,dtype=float).sort_index()
    check_y(y)
    for k in ["train","validation"]:
        t = a[k]
        require(np.array_equal(y.loc[t.index],t.y_true),f"Saved {k} labels disagree with reconstructed rows.")
    require(y.index.equals(sl.index[sl.split.ne("test")]),"Development labels are misaligned.")
    return raw,y,edges

def features(raw,cols):
    require(set(cols)<=TEXT and {"cleaned_text","text_word_count"}<=set(cols) and len(set(cols))==len(cols),
            "Unexpected feature block for the text model.")
    x = raw[["title","text","timestamp"]].copy()
    x = clean_review_dataframe(x).drop(columns=["helpful_vote","helpful_vote_num"],errors="ignore")
    result = engineer_review_features(x).loc[:,cols]
    require(result.index.equals(raw.index),"Feature order changed.")
    return result

def predict(bundle,x):
    c = bundle["classifier"]
    p = c.predict_proba(bundle["classifier_preprocessor"].transform(x))[:,list(c.classes_).index(1)]
    q = np.maximum(1.,bundle["positive_count_regressor"].predict(
        bundle["positive_count_preprocessor"].transform(x))*bundle["positive_target_scale"])
    require(np.isfinite(p).all() and np.isfinite(q).all() and ((0<=p)&(p<=1)).all(),"Invalid estimates.")
    return p,np.where(p>=P_COUNT,q,0.)

def load_and_replay(a,raw,y):
    # Only open a trusted artifact produced by your own benchmark.
    p = a["files"]["phase3_3_selected_model_bundle"]
    require(sha(p)==a["hashes"]["phase3_3_selected_model_bundle"],"Model changed.")
    with warnings.catch_warnings():
        warnings.simplefilter("error",InconsistentVersionWarning)
        b = joblib.load(p)
    require(b["protocol"]==PROTOCOL and b["test_target_used"] is False and b["target"]=="helpful_vote"
            and b["decision_threshold"]==P_COUNT and b["classifier"].class_weight is None
            and b["classifier"].loss=="log_loss" and b["positive_count_regressor"].loss=="epsilon_insensitive"
            and b["classifier"].alpha==1e-5 and b["positive_count_regressor"].alpha==.001,
            "The supplied model is outside the audited configuration.")
    cols = b["feature_lists"]["text_only"]
    x = features(raw.loc[y.index],cols)
    v = a["validation"]
    prob,pred = predict(b,x.loc[v.index])
    require(np.allclose(prob,v.p_positive,rtol=1e-6,atol=1e-7)
            and np.allclose(pred,v.prediction,rtol=1e-6,atol=1e-7),
            "Saved validation predictions failed replay. Check versions, feature code, sample and source order.")
    meta = a["sl"].loc[v.index,["dataset_category","age_bin"]].copy()
    meta["component"] = raw.loc[v.index,"component"]
    meta["length_band"] = np.where(x.loc[v.index,"text_word_count"]>=100,"100+ words","under 100 words")
    rep = reports(v.y_true,prob,pred,float(np.median(a["train"].y_true)),meta,a["alternatives"])
    return b,x,rep

def refit(b,x,y):
    require(x.index.equals(y.index) and len(y)==TRAIN+VALID,"Wrong refit population.")
    model = {k:clone(b[k]) for k in ("classifier_preprocessor","classifier",
                                      "positive_count_preprocessor","positive_count_regressor")}
    pos = y>0
    scale = max(float(np.quantile(y[pos],.95)),1.)
    with warnings.catch_warnings(), threadpool_limits(limits=4):
        warnings.simplefilter("error",ConvergenceWarning)
        model["classifier"].fit(model["classifier_preprocessor"].fit_transform(x),pos.astype(int).to_numpy())
        model["positive_count_regressor"].fit(
            model["positive_count_preprocessor"].fit_transform(x.loc[pos]),y[pos].to_numpy()/scale)
    model.update(positive_target_scale=scale,decision_threshold=P_COUNT,detection_threshold=P_FLAG,
                 development_median=float(y.median()),feature_lists={"text_only":list(x.columns)},
                 protocol=NEW,target="helpful_vote",test_target_used=False)
    return model

def fresh(raw,paths,edges):
    """Sample by eligibility only. Do not query or retain helpful_vote during this pass."""
    prior = raw.to_dict("records")
    users = set(raw.user_id)
    prod = {p for r in prior for p in products(r)}
    taken = {s for r in prior if (s:=signature(r)) is not None}
    chosen,logs = [],[]
    for number,(cat,n) in enumerate(ROWS.items()):
        lines = set(raw.loc[raw.dataset_category.eq(cat),"source_line"])
        rng = random.Random(NEW_SEED+number)
        reservoir = []
        limit = N_PER_CATEGORY + max(20,N_PER_CATEGORY//5)
        eligible = missing = overlap = 0
        print("Checking unseen reviewers and products in",cat,flush=True)
        with open_jsonl(paths[cat]) as f:
            last = 0
            for line_no,line in enumerate(f,1):
                last = line_no
                if line_no in lines:
                    continue
                r = json.loads(line)
                require(isinstance(r,dict),"Malformed JSON record. This version requires the original exports.")
                user,ids = first_nonempty(r,["user_id"]),products(r)
                if not user or not ids or not first_nonempty(r,["timestamp"]):
                    missing+=1
                    continue
                if user in users or not ids.isdisjoint(prod):
                    overlap+=1
                    continue
                eligible+=1
                j = eligible-1 if eligible<=limit else rng.randrange(eligible)
                if j<limit:
                    safe = project_row(r,cat,line_no)
                    if j==len(reservoir):
                        reservoir.append(safe)
                    else:
                        reservoir[j]=safe
        require(last==n and n==eligible+missing+overlap+len(lines),"Source length or accounting mismatch.")
        rng.shuffle(reservoir)
        kept = copies = 0
        for r in reservoir:
            sig = signature(r)
            if sig and sig in taken:
                copies+=1
                continue
            if sig:
                taken.add(sig)
            require(r["source_line"] not in lines and r["user_id"] not in users and
                    products(r).isdisjoint(prod),"External cohort intersects the study sample.")
            chosen.append(r)
            kept+=1
            if kept==N_PER_CATEGORY:
                break
        require(kept==N_PER_CATEGORY, f"Insufficient eligible unseen rows in {cat}. No fallback to E5.")
        logs.append(dict(category=cat,source_rows=n,original_lines=len(lines),missing=missing,
                         known_entity=overlap,eligible_before_copy_check=eligible,
                         reservoir=len(reservoir),copies_skipped_in_draw=copies,selected=kept))
    new = pd.DataFrame(chosen)
    require("helpful_vote" not in new and not new.duplicated(["dataset_category","source_line"]).any(),
            "A target or duplicate source position entered the new cohort.")
    ts = convert_timestamp(new.timestamp)
    require(ts.notna().all(),"An E6 time field is invalid.")
    new["age_bin"] = ["age_Q"+str(v+1) for v in np.searchsorted(edges[1:-1],ts.astype("int64"),side="left")]
    new["component"] = component_ids(new,scoped=False)
    new["identity"] = [row_digest(r) for r in chosen]
    return new,pd.DataFrame(logs)

def shift(raw,sl,new):
    frames=[]
    for name,df in [("original_80000",raw.assign(age_bin=sl.age_bin)),("E6",new)]:
        grp = df.groupby(["dataset_category","age_bin"]).size().rename("rows").reset_index()
        grp["share"] = grp.rows/grp.groupby("dataset_category").rows.transform("sum")
        frames.append(grp.assign(population=name))
    return pd.concat(frames,ignore_index=True)

def save_tables(folder,prefix,tables):
    for name,table in tables.items():
        table.to_csv(folder/(prefix+name+".csv"),index=False,mode="x")

def build(project,a):
    """Verify development predictions before fitting anything. Never join E6 labels here."""
    lock = a["lock"]
    require(not (lock/"score_started.json").exists(), "Evaluation has already started. Do not rebuild after access.")
    require(not (lock/"freeze.json").exists(), "Existing freeze detected. Use verify() in 3.4.")
    paths = raw_paths(a["cfg"])
    print("Indexing the fixed sample and checking the original files.",flush=True)
    file_hashes = {k:sha(p) for k,p in paths.items()}
    raw,y,edges = recover(a,paths)
    b,x,valid = load_and_replay(a,raw,y)
    print("Validation replay passed. Refitting the frozen two-stage model on",len(y),"rows.",flush=True)
    model = refit(b,x,y)
    del b,x
    new,flow = fresh(raw,paths,edges)
    xnew = features(new,model["feature_lists"]["text_only"])
    prob,pred = predict(model,xnew)
    new["length_band"] = np.where(xnew.text_word_count>=100,"100+ words","under 100 words")
    out = new[["dataset_category","source_line","identity","age_bin","length_band","component"]].copy()
    out["p_positive"],out["prediction"] = prob,pred
    out["flag"] = (prob>=P_FLAG).astype(int)
    out["gate"] = (prob>=P_COUNT).astype(int)
    # Stage in a new directory. A failed build never publishes an incomplete freeze.
    lock.mkdir(exist_ok=True)
    # Private artifacts include row locators and a fitted vocabulary.
    if not (lock/".gitignore").exists():
        (lock/".gitignore").write_text("*\n",encoding="utf-8")
    folder = lock/datetime.now(timezone.utc).strftime("bundle_%Y%m%d_%H%M%S_%f")
    folder.mkdir()
    out.to_csv(folder/"predictions.csv",index=False,mode="x")
    joblib.dump(model,folder/"model.joblib",compress=3)
    save_tables(folder,"validation_",valid)
    save_tables(folder,"",dict(sampling=flow,age_shift=shift(raw,a["sl"],new),
                               ablations=a["ablations"],exposure=a["exposure"].reset_index(),
                               E1_E5=a["cross"].reset_index()))
    require(file_hashes=={k:sha(p) for k,p in paths.items()} and
            a["hashes"]=={k:sha(p) for k,p in a["files"].items()}, "Inputs changed during preparation.")
    spec = dict(prepared=now(), plan=PLAN, folder=folder.name, versions=versions(), raw=file_hashes,
                sources=a["hashes"], artifacts={p.name:sha(p) for p in folder.iterdir()},
                development_rows=len(y), median=model["development_median"],q95=model["positive_target_scale"],
                classifier=model["classifier"].get_params(), regressor=model["positive_count_regressor"].get_params(),
                features=model["feature_lists"]["text_only"], rows=len(out), e6_labels_selected=False,
                component_count=int(new.component.nunique()), zero_known_entity_matches=True)
    require(not (lock/"score_started.json").exists(),"An evaluation started during preparation.")
    # Freeze commit is exclusive even when two notebooks were opened concurrently.
    write(lock/"freeze.json",spec)
    return folder

def verify(project):
    cfg,runs,lock = locations(project)
    require(not (lock/"score_started.json").exists(),"Scoring was already started. Preserve the receipt. Read saved results only.")
    manifest = lock/"freeze.json"
    require(manifest.is_file(),"No freeze found. Complete the corrected 3.3E and 3.3F first.")
    spec = read(manifest)
    require(spec["plan"]==PLAN and spec["versions"]==versions() and spec["e6_labels_selected"] is False,
            "Protocol or Python environment differs from the frozen version.")
    folder = resolve_local(lock,spec["folder"])
    _,files,_ = sources(project)
    require(spec["sources"]=={k:sha(p) for k,p in files.items()}, "Upstream code, configuration or inputs changed.")
    require({"predictions.csv","model.joblib"}<=set(spec["artifacts"]), "Incomplete freeze.")
    for name,digest in spec["artifacts"].items():
        require(sha(folder/name)==digest, f"Frozen {name} changed.")
    paths = raw_paths(cfg)
    require({k:sha(p) for k,p in paths.items()}==spec["raw"], "The raw files changed.")
    t = pd.read_csv(folder/"predictions.csv",float_precision="round_trip")
    require(list(t)==["dataset_category","source_line","identity","age_bin","length_band","component",
                      "p_positive","prediction","flag","gate"]
            and len(t)==spec["rows"]==len(ROWS)*N_PER_CATEGORY and not t.isna().any().any()
            and t.dataset_category.value_counts().to_dict()=={k:N_PER_CATEGORY for k in ROWS}
            and not t.duplicated(["dataset_category","source_line"]).any()
            and (t.source_line>0).all() and t.source_line.le(t.dataset_category.map(ROWS)).all()
            and t.identity.is_unique and t.p_positive.between(0,1).all()
            and np.isfinite(t.prediction).all() and t.prediction.ge(0).all()
            and np.array_equal(t.gate,t.prediction>0) and np.array_equal(t.gate,t.p_positive>=P_COUNT)
            and np.array_equal(t.flag,t.p_positive>=P_FLAG), "Frozen predictions failed integrity checks.")
    return spec,t,paths,lock,sha(manifest)

def score_once(project, *, authorize=False, anchor=""):
    """Fail closed before reading the first evaluation label, even on a repeated cell."""
    require(authorize is True, "Explicit authorization required. Scoring is disabled.")
    spec,t,paths,lock,digest = verify(project)
    require(anchor==digest and digest==sha(lock/"freeze.json"),"Use the exact reviewed freeze SHA-256.")
    # Exclusive creation is shared by every run directory of this project.
    write(lock/"score_started.json",dict(started=now(),freeze_sha256=digest,protocol=NEW))
    labels = [None]*len(t)
    for cat,path in paths.items():
        wanted = {int(t.at[i,"source_line"]):i for i in t.index[t.dataset_category.eq(cat)]}
        with open_jsonl(path) as f:
            for n,line in enumerate(f,1):
                if n not in wanted:
                    continue
                i = wanted[n]
                row = json.loads(line)
                require(row_digest(project_row(row,cat,n))==t.at[i,"identity"],"Row identity changed.")
                labels[i] = row["helpful_vote"]
    y = check_y(labels)
    require(spec["raw"]=={k:sha(p) for k,p in paths.items()}, "Source changed while scoring.")
    require(digest==sha(lock/"freeze.json") and sha(lock/spec["folder"]/"predictions.csv")==spec["artifacts"]["predictions.csv"],
            "Freeze or predictions changed while scoring.")
    tables = reports(y,t.p_positive,t.prediction,spec["median"],t)
    save_tables(lock,"final_",tables)
    write(lock/"score_completed.json",dict(completed=now(),freeze_sha256=digest,n=len(y),
          results={p.name:sha(p) for p in lock.glob("final_*.csv")}))
    return tables
