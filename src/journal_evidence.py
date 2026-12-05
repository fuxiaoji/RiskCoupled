"""Rebuild journal evidence from checksummed frozen study tables."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
R=ROOT/"results"
DATA=R/"archive"
F=BASE/"finance_dllm_research_20261023"
V={i:BASE/f"RiskCoupled_{i}_20261204" for i in range(2,9)}
EDIT=BASE/"RiskCoupled_Editable_20261204"
LEGACY=BASE/"RiskDiffLM_Paper_20261203"/"revision_final"
SOURCES={
 "us_scores": F/"riskdifflm_phase4/results/historical/scores_final.csv",
 "us_pairs": F/"riskdifflm_phase4/results/historical/pairs_final.csv",
 "us_resources": F/"riskdifflm_phase4/results/resources.csv",
 "us_factors_pairs": F/"riskdifflm_phase4/results/full_factor_pairs.csv",
 "fine_scores": F/"riskdifflm_phase5/results/representation/scores.csv",
 "fine_pairs": F/"riskdifflm_phase5/results/representation/pairs.csv",
 "fine_budget": F/"riskdifflm_phase5/results/representation/budget.csv",
 "coupling_ablations": F/"riskdifflm_phase5/results/historical/pairs.csv",
 "coupling_anchor_ablations": F/"riskdifflm_phase5/results/conditional/pairs.csv",
 "coupling_fixed_margins": F/"riskdifflm_phase6/results/experiment_a/pairs.csv",
 "china_daily_pairs": LEGACY/"results/cn_daily/test/paired.csv",
 "china_hourly_pairs": LEGACY/"results/cn_hourly/test/paired.csv",
 "scale5": V[7]/"results/archived_cross_market.csv",
 "marks_pairs": V[5]/"results/token_pairs.csv",
 "marks_scores": V[5]/"results/token_metrics.csv",
 "industry_order": V[5]/"results/industry_order.csv",
 "scale_early": V[6]/"results/discrete_pairs.csv",
 "wide_scores": V[7]/"results/discrete_scores.csv",
 "wide_pairs": V[7]/"results/discrete_pairs.csv",
 "wide_finance": V[7]/"results/portfolio_scores.csv",
 "wide_finance_pairs": V[7]/"results/portfolio_pairs.csv",
 "wide_joint_events": V[7]/"results/joint_exceedances.csv",
 "wide_timing64": V[7]/"results/timing_64.csv",
 "wide_timing128": V[7]/"results/timing_128.csv",
 "wide_training": V[7]/"results/training_registry.csv",
 "wide_calendar": V[7]/"results/data_calendar.csv",
 "wide_model_index": V[7]/"results/model_index.csv",
 "wide_data_index": V[7]/"results/data_index.csv",
 "credit_primary": V[8]/"results/primary_tests.csv",
 "credit_scores": V[8]/"results/discrete_scores.csv",
 "credit_pairs": V[8]/"results/discrete_pairs.csv",
 "credit_finance": V[8]/"results/portfolio_scores.csv",
 "credit_joint_events": V[8]/"results/joint_exceedances.csv",
 "credit_validation": V[8]/"results/validation_curves.csv",
 "credit_pilot": V[8]/"results/pilot_validation.csv",
 "credit_training": V[8]/"results/training.csv",
 "credit_gradient": V[8]/"results/early_credit.csv",
 "editable_pairs": EDIT/"results/paired.csv",
 "editable_scores": EDIT/"results/aggregate.csv",
 "editable_dates": EDIT/"results/date_index.csv",
 "editable_index": EDIT/"results/data_index.csv",
}

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def A(key):
    return read(DATA/(key+".csv"))

def select(rows,**kw):
    return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]

def get(rows,key,**kw):
    matched=select(rows,**kw)
    return float(np.mean([float(r[key]) for r in matched])) if matched else None

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def make_archive():
    entries=[]
    for key,src in SOURCES.items():
        dst=DATA/(key+".csv")
        if not dst.exists() or digest(src)!=digest(dst):
            shutil.copyfile(src,dst)
        entries.append(dict(key=key,bundle_path=dst.relative_to(ROOT).as_posix(),archive_path=src.as_posix(),
                            sha256=digest(dst),bytes=dst.stat().st_size,rows=len(read(dst))))
    headline=DATA/"headline_relative.csv"
    entries.append(dict(key="headline_relative",bundle_path=headline.relative_to(ROOT).as_posix(),
                        archive_path="Derived from the archived score files documented in headline_relative.csv",
                        sha256=digest(headline),bytes=headline.stat().st_size,rows=len(read(headline))))
    write(R/"source_manifest.csv",entries)

def prepare_figure_arrays():
    """Export seed means of the archived severity probabilities for portability."""
    manifest=[]
    for n in (64,128):
        sources=[V[5]/"results"/f"case_{n}_{s}_12_384.npz" for s in (42,1024,2026)]
        cases=[]
        for file in sources:
            with np.load(file,allow_pickle=False) as f:
                cases.append({k:f[k] for k in ("date","independent","shared","market_return","actual_count")})
        key=DATA/f"severity_case_{n}.npz"
        np.savez_compressed(key,date=cases[0]["date"],market_return=cases[0]["market_return"],
             actual_count=cases[0]["actual_count"],independent=np.mean([x["independent"] for x in cases],0),
             shared=np.mean([x["shared"] for x in cases],0))
        manifest.append(dict(bundle_path=key.relative_to(ROOT).as_posix(),sha256=digest(key),
                             inputs=" | ".join(f"{f.as_posix()} @{digest(f)}" for f in sources)))
    write(R/"figure_data_manifest.csv",manifest)

def pairs_for(key,**filters):
    schema={
        "us_pairs":("difference","lo","hi","n"),"fine_pairs":("difference","lo","hi","n"),
        "coupling_ablations":("difference","lo","hi","n"),
        "coupling_anchor_ablations":("difference","lo","hi","n"),
        "coupling_fixed_margins":("delta","lo","hi","n"),
        "scale5":("delta","lo","hi",""),"marks_pairs":("diff","lower","upper","dates"),
        "wide_pairs":("delta","lower","upper","dates"),"wide_finance_pairs":("delta","lower","upper","dates"),
        "credit_primary":("delta","lower","upper","dates"),"editable_pairs":("delta","lo","hi","days"),
    }
    rows=select(A(key),**filters)
    row,=rows
    d,l,h,n=schema[key]
    return dict(effect=float(row[d]),lo=float(row[l]),hi=float(row[h]),n=row.get(n,""),
                p=row.get("p",""),holm_p=row.get("holm_p",""))

def matrix():
    x=[]
    def put(group,fmt,endpoint,contrast,keys,detail,**filt):
        row=pairs_for(keys,**filt)
        interpretation=("upper bound below zero" if row["hi"]<0 else
                        "lower bound above zero" if row["lo"]>0 else "interval crosses zero")
        x.append(dict(study=group,protocol=fmt,estimand=endpoint,contrast=contrast,**row,
                      statement=interpretation,scope=detail,source=f"results/archive/{keys}.csv",
                      filter="; ".join(f"{k}={v}" for k,v in filt.items())))
    for a,b in (("ar7","ar3"),("mdlm7","mdlm3"),("d3pm7","d3pm3"),("d3pm7","ar7"),
                ("d3pm7","student_t"),("d3pm7","direct_count"),("d3pm_representation","ar_representation"),
                ("risk_fast","d3pm7"),("risk_slow","d3pm7")):
        for met in ("count_rps","risk_brier","es_fz0"):
            if select(A("us_pairs"),a=a,b=b,metric=met):
                put("Token alphabet","U.S. 2262 industry days","marginal "+met,a+" minus "+b,"us_pairs",
                    "phase 4 ensemble before scoring",a=a,b=b,metric=met)
    for r in A("fine_pairs"):
        if r["metric"] in ("count_rps","risk_brier","industry_rps"):
            put("Fine labels × ordinal noise","U.S. 2262 industry days",r["metric"],r["comparison"],"fine_pairs",
                "phase 5 factorial with same coarse labels",comparison=r["comparison"],metric=r["metric"])
    for r in A("scale5"):
        put("Market–count coupling",r["panel"],"conditional count RPS","joint bridge minus "+r["comparator"],
            "scale5","historic refits; alternate proxies overlap calendars",panel=r["panel"],comparator=r["comparator"])
    put("Reverse step intervention","U.S. legacy industry calendar","marginal count RPS",
        "all-step count minus terminal-only count","coupling_ablations","matched archived phase 5",
        a="all_count",b="last_count",metric="count_rps")
    put("Reverse step intervention","U.S. 420 legacy test anchors","conditional count RPS",
        "market–count minus all-step count","coupling_anchor_ablations","matched archived phase 5",
        a="market_count",b="all_count",metric="conditional_count_rps")
    for baseline in ("frozen","mixture2"):
        put("Equal output margins","U.S. 420 legacy test anchors","conditional count RPS",
            "market–count minus "+baseline,"coupling_fixed_margins","IPF fixes both forecast margins",
            setup="primary",setting="both",model="market_count",comparator=baseline,
            metric="conditional_rps",subset="all")
    portfolio_metrics=("CRPS","FZ0","breach","VaR","ES")
    for width in (64,128):
        for m in ("joint_nll","exact_extreme_pair_brier"):
            put("Same-marginal severity",f"{width} A-share stocks",m,"shared minus independent","marks_pairs",
                "phase 5 same-context within-law intervention",width=width,steps=12,ref_steps=12,
                paths=384,model="shared",reference="independent",metric=m)
        for ref in ("direct","direct_long","sequential","matched6","ordinary3","uniform_last_step"):
            put("Quota identity",f"{width} A-share stocks","conditional identity NLL","stable versus "+ref,
                "wide_pairs","fixed scale and severity; 7.0",width=width,model="quota_refit3",
                reference=ref,metric="identity_nll")
        for m in ("joint_nll","native6_marks_joint_nll"):
            put("Complete forecast",f"{width} A-share stocks",m,"stable versus extended ordinal AR",
                "wide_pairs","nats/stock; exact name denotes the primary or alternate severity law",
                width=width,model="quota_refit3",reference="arplus",metric=m)
        put("Complete forecast",f"{width} A-share stocks","native6_marks_joint_nll",
            "stable versus extended direct identity","wide_pairs",
            "same frozen scale and alternate severity law; isolates identity at the complete-system endpoint",
            width=width,model="quota_refit3",reference="direct_long",metric="native6_marks_joint_nll")
        for k in ("quota_refit3","quota_native6"):
            for m in portfolio_metrics:
                put("Portfolio forecast",f"{width} A-share stocks","equal weight "+m,k+" versus extended ordinal AR",
                    "wide_finance_pairs","unconditional scenario mixture; positive loss convention",width=width,
                    model=k,reference="arplus",portfolio=0,level=.95,metric=m)
    for r in A("credit_primary"):
        put("Whole-chain continuation",f'{r["width"]} A-share stocks',r["metric"],"full vs "+r["reference"],
           "credit_primary","four-test Holm family",width=r["width"],model="full",
           reference=r["reference"],metric=r["metric"])
    for q in ("random_pooled","random10","random25","random50","random75","industry39"):
        for m in ("nll","nll_half","pair_brier","equal_crps"):
            put("Editable financial scenarios",q,m,"quota diffusion vs exact direct","editable_pairs",
                "128-stock historical conditional diagnosis with latent market/count",query=q,model="diffusion",metric=m)
    for width in (64,128):
        t=A("wide_timing"+str(width))
        filters=dict(width=width,batch=8,paths=384)
        cold=get(t,"median_ms",**filters,model="quota_refit3",scope="cold")
        old=get(t,"median_ms",**filters,model="archived6",scope="standalone")
        x.append(dict(study="Generation cost",protocol=f"{width} A-share stocks",estimand="median ms/origin",
                      contrast="three-step cold minus original twelve-step",effect=cold-old,lo="",hi="",n="",
                      p="",holm_p="",statement="synchronized benchmark point estimates",
                      scope="384 scenarios each, 8 origins/batch, includes return decoding",
                      source=f"results/archive/wide_timing{width}.csv",filter="quota_refit3 cold; archived6 standalone; batch=8"))
    source=R/"baseline_trading_day_pairs.csv"
    if source.exists():
        for rec in read(source):
            lo,hi=float(rec["low95"]),float(rec["high95"])
            statement=("upper bound below zero" if hi<0 else
                       "lower bound above zero" if lo>0 else "interval crosses zero")
            x.append(dict(study="Submission-wide baseline evaluation",
                          protocol=f'{rec["width"]} A-share stocks',estimand=rec["metric"],
                          contrast=f'{rec["candidate"]} minus {rec["model"]}',
                          effect=rec["delta_rc_minus_comparator"],lo=lo,hi=hi,n=rec["dates"],p="",holm_p="",
                          statement=statement,scope="historical matched origins, paired trading-day interval",
                          source=source.relative_to(ROOT).as_posix(),
                          filter="; ".join(f"{k}={rec[k]}" for k in ("width","candidate","model","metric"))))
    write(ROOT/"EVIDENCE_MATRIX.csv",x)

def alternate_likelihood():
    metric="native6_marks_joint_nll"
    source=A("wide_scores")
    out=[]
    for width in (64,128):
        means={}
        for model in ("quota_refit3","direct_long","arplus"):
            scores=select(source,width=width,model=model,metric=metric)
            assert len(scores)==3 and {int(q["seed"]) for q in scores}=={42,1024,2026}
            means[model]=float(np.mean([float(q["value"]) for q in scores]))
        for model in ("quota_refit3","direct_long","arplus"):
            paired={}
            if model!="quota_refit3":
                paired=pairs_for("wide_pairs",width=width,model="quota_refit3",reference=model,metric=metric)
                np.testing.assert_allclose(means["quota_refit3"]-means[model],paired["effect"],atol=1e-8,rtol=0)
            out.append(dict(width=width,model=model,joint_nll_per_stock=means[model],
                            severity="native ordinal AR law" if model=="arplus" else "frozen alternate severity",
                            rc_minus_row=paired.get("effect",""),low95=paired.get("lo",""),
                            high95=paired.get("hi",""),dates=paired.get("n",""),seeds=3))
    write(R/"alternate_joint_nll_comparison.csv",out)

def pressure():
    rows=sum([read(R/f"pressure_seed{s}.csv") for s in (42,1024,2026)],[])
    write(R/"pressure_all.csv",rows)
    metrics=("evidence_log","ess","expected_count","market_lower","at_least100","var95","es95")
    out=[]
    for k in (0,4,8,21):
        for m in ("direct","diffusion"):
            for met in metrics:
                val=[float(r[met]) for r in select(rows,known=k,model=m) if np.isfinite(float(r[met]))]
                if val:
                    q1,med,q3=np.quantile(val,[.25,.50,.75])
                    out.append(dict(known=k,model=m,metric=met,n=len(val),mean=np.mean(val),p25=q1,p50=med,p75=q3,
                                    unit="natural log probability" if met=="evidence_log" else "raw"))
    write(R/"pressure_summary.csv",out)
    write(R/"pressure_date48.csv",select(rows,rank=48))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--frozen-only",action="store_true",help="Rebuild summaries from this archive without sibling workspaces.")
    args=parser.parse_args()
    if not args.frozen_only:
        make_archive()
        prepare_figure_arrays()
    matrix()
    alternate_likelihood()
    pressure()
