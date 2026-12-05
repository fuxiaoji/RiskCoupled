"""Create journal tables with explicit model, metric and protocol labels."""
from pathlib import Path
import math

from journal_evidence import ROOT,R,A,read,select,get,pairs_for
from journal_baselines import GROUPS, build as build_baselines

G=ROOT/"manuscript"/"generated"
LABEL={"quota_refit3":"RiskCoupled, primary severity","quota_native6":"RiskCoupled, alternate severity",
       "quota3":"Quota, three steps before refinement","quota6":"Quota, six steps",
       "ordinary3":"Ordinary conditional D3PM","history":"History-only structured",
       "sequential":"Quota AR","matched6":"Earlier diffusion identity","archive6":"Original twelve-step diffusion",
       "archived6":"Original twelve-step diffusion","arplus":"Extended ordinal AR","copula":"Dynamic factor t-copula",
       "direct":"Direct identity","direct_long":"Extended direct",
       "direct_long_native":"Extended direct, alternate severity","uniform_last_step":"Uniform prefix + final bridge",
       "ar3":"AR, 3 bins","ar7":"AR, 7 bins","d3pm3":"D3PM, 3 bins","d3pm7":"D3PM, 7 bins",
       "mdlm3":"Masked diffusion, 3 bins","mdlm7":"Masked diffusion, 7 bins",
       "direct_count":"Direct multinomial count","student_t":"Dynamic Student-t copula"}
def ci(x,d=3,scale=1000,stack=False):
    f=lambda k:f"{x[k]*scale:+.{d}f}"
    value="$"+f("effect")+"$"
    bounds="[$"+f("lo")+"$, $"+f("hi")+"$]"
    return r"\shortstack[r]{"+value+r"\\{}"+bounds+"}" if stack else value+" "+bounds
def pct(x,d=2):
    return f"{x*100:.{d}f}" if x is not None and math.isfinite(x) else "--"
def num(x,d=5,scale=1):
    return f"{x*scale:.{d}f}" if x is not None and math.isfinite(x) else "--"
def table(stem,cap,label,spec,header,body,wide=True,extra=""):
    env="table*" if wide else "table"
    gap="2.5pt" if stem=="factorial" else "4pt"
    text=(rf"\begin{{{env}}}[t]\centering\small\setlength{{\tabcolsep}}{{{gap}}}\caption{{{cap}}}\label{{{label}}}"+"\n"+
          rf"\begin{{tabular}}{{{spec}}}\toprule"+"\n"+header+r" \\ \midrule"+"\n"+
          "\n".join(r+r" \\" for r in body)+"\n"+r"\bottomrule\end{tabular}"+"\n"+
          extra+"\n"+rf"\end{{{env}}}"+"\n")
    (G/(stem+".tex")).write_text(text,encoding="utf-8")

def data_table():
    early=[r"U.S. legacy daily & 2,747 complete joint labels & 1,258 dates, 2012--2016 & 2,262 dates, 2017--2025",
           r"U.S. legacy conditional diagnostic & Shared legacy fits & 420 validation anchors & 420 test anchors",
           r"U.S. market + industry daily & 3,735 dates & 1,258 dates & 2,262 dates, 2017--2025",
           r"A-share daily industry baskets & 908 dates, 2019--2022 & 242 dates, 2023 & 484 dates, 2024--2025",
           r"A-share 60-minute baskets & 1,819 origins, 2019--2022 & 484 origins, 2023 & 967 origins on 484 dates"]
    for w in (64,128):
        x=[select(A("wide_calendar"),width=w,split=k)[0] for k in ("train","validation","historical_test")]
        early.append(rf"A-share \({w}\)-stock panel & {int(x[0]['origins']):,} rolling origins & "
                     rf"{x[1]['origins']} origins, 2023 & {x[2]['origins']} origins on {x[2]['dates']} dates")
    table("data","Evaluation cohorts. Alternate Chinese proxies reuse the two industry-basket calendars. The high-dimensional stock panels are separate studies. Training and scored dates have different roles.",
          "tab:data","lccc","Panel & Training & Validation & Historical test",early)

def representation():
    scores=A("us_scores")
    dat=[]
    for m in ("d3pm7","d3pm3","ar7","ar3","mdlm7","mdlm3","student_t","direct_count"):
        r=select(scores,method=m)[0]
        dat.append(" & ".join([LABEL[m],num(float(r["count_rps"])),num(float(r["risk_brier"])),
                    pct(float(r["var_hit"])),num(float(r["es_fz0"]),3)]))
    table("universe",r"U.S. seven- and three-bin comparison on 2,262 dates. Distress count RPS uses the same lower-tail definition. The Brier endpoint uses at least three distressed industries. The VaR column is the realized exceedance percentage at nominal 5\%. The signs of financial endpoints are interpreted separately.",
          "tab:alphabet","lrrrr","Method & Count RPS & Brier & VaR exceedance (\\%) & FZ0",dat)
    dat=[]
    for a,b in (("d3pm7","d3pm3"),("d3pm7","ar7"),("d3pm7","student_t"),("d3pm7","direct_count"),("ar7","ar3"),
                ("mdlm7","mdlm3"),("d3pm_representation","ar_representation")):
        name="D3PM seven-minus-three minus AR seven-minus-three" if a.endswith("representation") else LABEL[a]+" minus "+LABEL[b]
        val=[ci(pairs_for("us_pairs",a=a,b=b,metric=k)) if select(A("us_pairs"),a=a,b=b,metric=k) else "--"
             for k in ("count_rps","risk_brier")]
        dat.append(" & ".join([name,*val]))
    table("alphabet_pairs",r"Paired contrasts for the U.S. alphabet benchmark. Differences and 95\% paired intervals are multiplied by \(10^3\). The interaction compares within-architecture alphabet changes.",
          "tab:alphabetpairs","lcc","Contrast & Count RPS & Brier for at least 3 distressed",dat)
    keys=(("true_minus_permuted_ordered","True vs. permuted, ordinal"),
          ("true_minus_permuted_uniform","True vs. permuted, uniform"),
          ("ordered_minus_uniform_true","Ordinal vs. uniform, true"),
          ("ordered_minus_uniform_permuted","Ordinal vs. uniform, permuted"),
          ("fine_label_main","True-label main effect"),("ordered_kernel_main","Ordinal-kernel main effect"),
          ("fine_x_ordered","Fine label by ordinal noise"))
    dat=[]
    for k,tag in keys:
        val=[ci(pairs_for("fine_pairs",comparison=k,metric=m)) for m in ("count_rps","risk_brier","industry_rps")]
        dat.append(" & ".join([tag,*val]))
    table("factorial",r"Fixed seven-state factorial intervention. Results share the same coarse evaluation labels. The last row is the difference in the fine-label contrast across kernels. Score differences and paired intervals are multiplied by \(10^3\).",
          "tab:factorial","lccc","Contrast & Count RPS & Brier & Coarse industry RPS",dat,extra=(
          r"\par\smallskip\small The count-RPS cell means for true/ordinal, permuted/ordinal, true/uniform and permuted/uniform are "
          +" / ".join(num(get(A("fine_scores"),"count_rps",model=m),6) for m in
                                     ("true_ordered","permuted_ordered","true_uniform","permuted_uniform"))+"."))

def scale():
    source=A("scale5")
    rows=[]
    for panel in dict.fromkeys(r["panel"] for r in source):
        rows.append(panel+" & "+" & ".join(ci(pairs_for("scale5",panel=panel,comparator=k))
                                 for k in ("product","mixture2","ar")))
    table("scale",r"Historical scope of market--count coupling. Nominal paired intervals for conditional count RPS. Differences are joint bridge minus named benchmark, multiplied by \(10^3\). Alternate Chinese market proxies use overlapping calendars.",
          "tab:scale","lccc","Panel & Product bridge & Two-component diffusion & AR",rows)
    for study,slug,label in (("china_daily_pairs","daily","tab:china_daily"),):
        records=A(study)
        pick=[r for r in records if r["block"]=="20" and r["holm_p"] and "rps" in r["metric"].lower()]
        rows=[]
        for r in pick:
            vals={"effect":float(r["delta"]),"lo":float(r["low95"]),"hi":float(r["high95"])}
            rows.append(r["baseline"].replace("_"," ")+ " & "+r["metric"].replace("_"," ")+" & "+ci(vals)+" & "+num(float(r["holm_p"]),4))
        if rows:
            table(slug,r"A-share daily archived Holm family for the replacement proxy. Score differences and intervals in \(10^{-3}\). Rows use block length 20.",
                label,"llcr","Baseline & Endpoint & Difference and nominal 95\\% interval & Holm $p$",rows)

def multiplier(x):
    if x is None:
        return "--"
    if 0.01 <= x < 1000:
        return f"{x:.3g}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return "$"+rf"{mantissa}\times10^{{{int(exponent)}}}"+"$"


def baseline_tables():
    wide_scores, finance = build_baselines()
    review = R / "matched_direct_pairs.csv"
    sensitivity = R / "mdlm_budget_summary.csv"
    for row in wide_scores:
        if row["model"] == "direct_long" and review.is_file():
            for score in select(read(review), width=row["width"]):
                if score["metric"] in ("CRPS", "FZ0", "breach"):
                    row[score["metric"]] = float(score["extended_direct"])
        if row["model"] == "mdlm" and sensitivity.is_file():
            result, = select(read(sensitivity), width=row["width"], stratum="all", budget=1536)
            row["conditional_count_rps"] = float(result["mdlm_rps"])
    for width in (64,128):
        rows = [r for r in wide_scores if r["width"]==width and any(r[m] is not None for m in
                ("joint_nll","conditional_count_rps","asset_brier_ex_ante","pair_brier_ex_ante","CRPS"))]
        rc_nll = next(r["joint_nll"] for r in rows if r["model"]=="rc_alternate")
        wide, tails = [], []
        for group in GROUPS:
            group_rows = [r for r in rows if r["family"]==group]
            if not group_rows:
                continue
            wide.append(rf"\addlinespace[2pt] \multicolumn{{8}}{{@{{}}l}}{{{group.upper()}}}")
            tails.append(rf"\addlinespace[2pt] \multicolumn{{9}}{{@{{}}l}}{{{group.upper()}}}")
            for r in group_rows:
                nll = r["joint_nll"]
                reduction = 100 * (nll-rc_nll)/nll if nll is not None else None
                wide.append(" & ".join((
                    r["name"],num(nll,6),num(reduction,2),
                    num(r["conditional_count_rps"],5),num(r["asset_brier_ex_ante"],5),
                    num(r["pair_brier_ex_ante"],5),num(r["CRPS"],3,1000),pct(r["breach"])
                )))
                def f(metric,portfolio,level=.95):
                    return next((x["value"] for x in finance if x["width"]==width and
                                 x["model"]==r["model"] and x["metric"]==metric and x["portfolio"]==portfolio
                                 and x["level"]==level), None)
                if r["VaR"] is not None:
                    tails.append(" & ".join((
                        r["name"],pct(r["VaR"],3),pct(r["ES"],3),num(r["FZ0"],3),
                        pct(f("VaR",0,.99),3),pct(f("ES",0,.99),3),num(f("FZ0",0,.99),3),
                        pct(f("joint_event_probability",0),2),num(f("joint_event_brier",0),4)
                    )))
        table(f"wide{width}",rf"{width}-stock benchmark. Count RPS is conditional on the realized market grade. Individual and pair Brier, equal-weight CRPS and 95\% VaR hit rates use ex-ante forecasts. Lower is better for each proper score. The nominal VaR hit rate is 5\%.",
              f"tab:wide{width}","@{}lrrrrrrr@{}",
              r"Model & \shortstack[r]{Joint NLL\\per stock} & \shortstack[r]{NLL reduction\\(\%)} & \shortstack[r]{Count\\RPS} & \shortstack[r]{Stock\\Brier} & \shortstack[r]{Pair\\Brier} & \shortstack[r]{CRPS\\$\times10^3$} & \shortstack[r]{VaR hit\\(\%)}",
              wide,extra=(r"\par\smallskip\footnotesize The NLL reduction is relative to the named row, using RiskCoupled with alternate severity. Positive values favor RiskCoupled. The supplement lists the full-state probability ratios. "
                          r"A dash marks an unavailable score. Historical simulation and the archived copula have no comparable full ordinal likelihood. "
                          r"Extended Direct (alternate) supplies its likelihood. The primary-severity model supplies its portfolio scores."))
        table(f"base_fin_{width}",rf"{width}-stock ex-ante portfolio tail scores. VaR and ES for the equal-weight portfolio and joint-event probability are percentages. The joint event occurs when equal-weight and Shanghai-tilted losses both exceed their frozen 95th-percentile training thresholds. Scores for all portfolios, quantile levels and joint events are supplied in the results CSV.",
              f"tab:basefin{width}","@{}lrrrrrrrr@{}",
              r"Model & VaR95 & ES95 & FZ0$_{95}$ & VaR99 & ES99 & FZ0$_{99}$ & Joint prob. & Joint Brier",
              tails)
    ratios = {}
    for row in wide_scores:
        ratios.setdefault((row["model"],row["name"]),{})[row["width"]] = row["probability_ratio_rc_alt_over_model"]
    ratio_rows = [" & ".join((name,multiplier(by_width[64]),multiplier(by_width[128])))
                  for (model,name),by_width in ratios.items()
                  if model!="rc_alternate" and any(v is not None for v in by_width.values())]
    table("baseline_state_ratios",r"Geometric mean probability ratio for a realized market-and-stock state. The numerator is RiskCoupled with alternate severity and the denominator is the named comparator. Ratios use \(\exp(D\,(\mathrm{NLL}_{b}-\mathrm{NLL}_{\mathrm{RC}}))\) on the matched historical trading days. The geometric aggregation can amplify per-stock differences at large \(D\).",
          "tab:basestate","lrr","Comparator & 64 stocks & 128 stocks",ratio_rows)


def wide():
    baseline_tables()
    dat=[]
    for ref in ("direct","direct_long","sequential","matched6","ordinary3","uniform_last_step"):
        cols=[]
        for w in (64,128):
            cols.extend(ci(pairs_for("wide_pairs",width=w,model="quota_refit3",reference=ref,metric=m),stack=True)
                        if select(A("wide_pairs"),width=w,model="quota_refit3",reference=ref,metric=m) else "--"
                        for m in ("identity_nll","pair_brier_given_market_count"))
        dat.append(LABEL[ref]+" & "+" & ".join(cols))
    table("identity",r"Matched-width identity ablation. Stable three-step model minus comparator. Paired nominal \(95\%\) intervals with score differences multiplied by \(10^3\). All arms use a common conditional information set.",
          "tab:identity","lcccc","Control & 64 NLL & 64 pair Brier & 128 NLL & 128 pair Brier",dat)
    dat=[]
    for w in (64,128):
        for k in ("quota_refit3","quota_native6"):
            vals=[]
            for field,scale0,digits in (("CRPS",1000,3),("FZ0",1,3),("breach",100,2)):
                v=pairs_for("wide_finance_pairs",width=w,model=k,reference="arplus",portfolio=0,level=.95,metric=field)
                vals.append(ci(v,digits,scale0,stack=True))
            metric="native6_marks_joint_nll" if k=="quota_native6" else "joint_nll"
            vals.insert(0,ci(pairs_for("wide_pairs",width=w,model="quota_refit3",reference="arplus",metric=metric),stack=True))
            dat.append(" & ".join([str(w),("Primary" if k=="quota_refit3" else "Alternate"),*vals]))
    table("ar",r"Complete system minus extended ordinal AR. Nominal paired 95\% intervals. Joint NLL and CRPS differences are multiplied by \(10^3\). FZ0 is reported in score units and the 95\%-VaR hit difference is in percentage points.",
          "tab:ar","rlcccc","Stocks & Severity & Joint NLL & CRPS & FZ0 & VaR hit",dat)
    matched_direct()
    mdlm_budget()


def matched_direct():
    path = R / "matched_direct_pairs.csv"
    data = read(path)
    labels = {"identity_nll": ("Conditional identity NLL", 1000, 4),
              "joint_nll_primary": ("Joint NLL, Primary Severity", 1000, 4),
              "joint_nll_alternate": ("Joint NLL, Alternate Severity", 1000, 4),
              "CRPS": ("CRPS, Primary Severity", 1000, 4), "FZ0": ("FZ0, Primary Severity", 1, 3),
              "breach": (r"95\% VaR breach, Primary Severity", 100, 2)}
    body = []
    for width in (64, 128):
        for j, item in enumerate(select(data, width=width)):
            label, scale0, digits = labels[item["metric"]]
            effect = {key: float(item[src]) for key, src in (("effect", "delta"), ("lo", "lower"), ("hi", "upper"))}
            body.append(" & ".join((str(width) if j == 0 else "", label,
                                   num(float(item["riskcoupled"]), digits, scale0),
                                   num(float(item["extended_direct"]), digits, scale0),
                                   ci(effect, digits, scale0))))
        timing = R / "matched_direct" / f"extended_direct_timing_{width}.csv"
        if timing.is_file():
            timed = read(timing)
            for batch in (1, 8):
                for scope in ("cold", "cached"):
                    values = [float(select(timed, model=model, batch=batch, scope=scope)[0]["median_ms_per_origin"])
                              for model in ("riskcoupled", "extended_direct")]
                    body.append(f" & {scope.capitalize()} time, batch {batch} & {values[0]:.2f} & {values[1]:.2f} & --")
    table("matched_direct", r"Shared-head comparison with Extended Direct. Forecasts use the same size-specific origins, frozen scale table and severity law. All portfolio and timing rows use Primary Severity. NLL and CRPS are shown in \(10^{-3}\), breaches in percent, FZ0 in score units and timing in milliseconds per origin.",
          "tab:matcheddirect", "@{}rlrrr@{}", "Stocks & Score or time & RiskCoupled & Extended Direct & Difference [paired interval]",
          body, extra=(r"\par\smallskip\footnotesize Score differences are RiskCoupled minus Extended Direct, averaged across seeds within origin and then within trading day. Nominal 95\% intervals use 20-day circular blocks. Absolute NLLs use trading-day means and other score columns use origin means. Portfolio forecasts use 384 scenarios and the common decoder. Timing uses the first eight validation origins, with cold and cached scale calculations timed separately on the same GPU."))


def mdlm_budget():
    path = R / "mdlm_budget_summary.csv"
    if not path.is_file():
        return
    data = read(path)
    body = []
    for w in (64,128):
        for b in (384,768,1536):
            full, = select(data, width=w, budget=b, stratum="all")
            tail, = select(data, width=w, budget=b, stratum="market_0_1")
            delta = {k: float(full[src]) for k, src in (("effect","delta"),("lo","lower"),("hi","upper"))}
            body.append(" & ".join([str(w), str(b), f"{float(full['mdlm_rps']):.5f}",
                        f"{float(tail['mdlm_rps']):.5f}", f"{float(full['ess_mean']):.1f}",
                        ci(delta, 3, 1000), f"{float(full['aggregate_mc_se'])*1e3:.3f}",
                        f"{float(full['timed_seconds']):.1f}"]))
    table("mdlm_budget", r"Conditional MDLM integration with frozen checkpoints. Budgets are nested using independent blocks of 384 paths. RPS is averaged by trading day. Tail denotes realized market grades 0--1. Differences are Primary Severity RiskCoupled minus MDLM, scaled by \(10^3\).",
          "tab:mdlmbudget", "@{}rrrrrlrr@{}", "Stocks & Paths & RPS & Tail RPS & ESS & Difference [paired interval] & MC SE & Time (s)",
          body, extra=r"\par\smallskip\footnotesize The Monte Carlo SE is for the aggregate MDLM RPS in units of \(10^{-3}\) and is estimated by linearizing the self-normalized probabilities. It measures integration error conditional on the fixed dataset and weights. The time is the sum of proposal-block wall times in the replay, with shared GPU load during some blocks. The paired interval reflects trading-day sampling.")
    first, second = [select(data, width=w, budget=1536, stratum="all")[0] for w in (64, 128)]
    parts = [rf"\providecommand{{\{tag}}}{{{100*float(row['relative_improvement']):.1f}}}"
             for tag,row in (("MdlmSmall", first), ("MdlmWide", second))]
    for tag, row in (("MdlmSmallEffect", first), ("MdlmWideEffect", second)):
        point, lower, upper = (-float(row[k]) for k in ("delta", "upper", "lower"))
        parts.append(rf"\providecommand{{\{tag}}}{{\({point:.5f}\ [{lower:.5f},{upper:.5f}]\)}}")
    (G / "mdlm_text.tex").write_text("\n".join(parts) + "\n", encoding="utf-8")

def applications():
    pressure=read(R/"pressure_summary.csv")
    dat=[]
    for k in (0,4,8,21):
        for m in ("direct","diffusion"):
            get0=lambda j:get(pressure,"p50",known=k,model=m,metric=j)
            dat.append(" & ".join([str(k),("Exact direct" if m=="direct" else "Quota diffusion"),
                pct(math.exp(get0("evidence_log")),3),num(get0("ess"),1),num(get0("expected_count"),2),
                pct(get0("market_lower"),1),pct(get0("var95"),3),pct(get0("es95"),3)]))
    table("pressure",r"Illustrative frozen 128-stock pressure ladder. Table entries are medians over 96 dates and three seeds. Event probability, market lower two bins, and portfolio loss levels are percentages. ESS is per 256 weighted prefixes. Exact direct uses deterministic summation.",
          "tab:pressure","rlrrrrrr","Observed distress & Model & Event mass & ESS & Count & Market tail & VaR95 & ES95",dat)
    dat=[]
    for k in ("random_pooled","random10","random25","random50","random75","industry39"):
        dat.append(k.replace("random_pooled","Four random masks").replace("random","Random ").replace("industry39","Industry 39")+
           " & "+" & ".join(ci(pairs_for("editable_pairs",query=k,model="diffusion",metric=m),3,s)
                            for m,s in (("nll",1000),("pair_brier",1000),("equal_crps",10000))))
    table("queries",r"128-stock historical partial-identity diagnosis. Diffusion minus analytic direct generator. Only the four-random-mask pooled identity NLL was the designated main comparison. Paired nominal intervals are given for all rows.",
          "tab:editable","lccc",r"Reveal & NLL \(\times10^3\) & Pair Brier \(\times10^3\) & CRPS \(\times10^4\)",dat)

if __name__=="__main__":
    data_table()
    representation()
    scale()
    wide()
    applications()
