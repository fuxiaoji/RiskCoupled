"""Build journal vector figures from frozen statistics and recorded cases."""
from pathlib import Path
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
import numpy as np

from journal_evidence import ROOT,R,DATA,A,read,select,get,pairs_for
from journal_tables import LABEL

F=ROOT/"figures"
B="#304F9A"; T="#00796B"; O="#B3631E"; K="#182A3C"; G="#607183"; L="#D9E4EE"
PLAIN=("quota_refit3","quota_native6","arplus","copula","history")
NICK={"quota_refit3":"Quota, primary","quota_native6":"Quota, alternate","arplus":"Ordinal AR",
      "copula":"Factor t-copula","history":"History-only","archived6":"Original 12-step",
      "archive6":"Original 12-step","quota6":"Quota 6-step","ordinary3":"Ordinary D3PM",
      "direct":"Direct identity","sequential":"Quota AR","matched6":"Earlier identity"}
STYLE={"quota_refit3":(T,"o"),"quota_native6":(B,"s"),"arplus":(K,"X"),"copula":(O,"^"),
       "history":(G,"P"),"archive6":("#8D607E","v"),"quota6":("#4F8C93","d"),
       "ordinary3":("#69732B","v"),"direct":(O,"s"),"sequential":(K,"P"),"matched6":("#8D607E","h")}

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.4,"pdf.fonttype":42,"svg.fonttype":"none",
                     "axes.spines.right":False,"axes.spines.top":False,"text.color":K,"axes.labelcolor":K})

def save(f,n):
    for ext in ("pdf","svg"):
        f.savefig(F/f"{n}.{ext}",bbox_inches="tight",pad_inches=.04)
    plt.close(f)

def pt(x,k,**filt):
    v=select(x,**filt)
    r,=v
    return float(r[k])

def box(ax,x,y,w,h,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.012,rounding_size=.085",
                 edgecolor="#C9D6E2",facecolor=fc,linewidth=.75))

def arrow(ax,x,y,w,h,color=K):
    ax.add_patch(FancyArrowPatch((x,y),(w,h),arrowstyle="-|>",mutation_scale=11,lw=.95,color=color))

def states(ax,x,y,flags,step=.17,ms=28):
    px=x+step*np.arange(len(flags))
    ax.scatter(px,y*np.ones(len(flags)),s=ms,color=[T if q else L for q in flags],edgecolors="none")

def teaser():
    """A single-width narrative with held score summaries in the right panel."""
    f=plt.figure(figsize=(11.9,3.90),facecolor="white")
    ax=f.add_axes([0,0,1,1],xlim=(0,11.9),ylim=(0,3.90))
    ax.axis("off")
    for x,label,title,color in ((.18,"A","Equal marginals",B),
                             (2.91,"B","Structured generation",T),
                             (7.69,"C","Historical evidence",K)):
        ax.text(x,3.69,label,fontsize=13,weight="bold",color=color,va="center")
        ax.text(x+.32,3.69,title,fontsize=13,weight="bold",color=K,va="center")
    ax.vlines([2.74,7.51],.29,3.76,color="#CBD7E1",lw=1)

    ax.text(.20,2.98,"Two stocks, each at 25% risk",fontsize=11,weight="bold")
    ax.text(.20,2.65,"Probability both are distressed",fontsize=10,color=G)
    for y,p,name,col in ((1.99,.0625,"Independent",B),(1.16,.25,"Perfectly shared",T)):
        ax.text(.20,y+.21,name,fontsize=10.7,color=K)
        ax.barh(y,p*7.0,left=.20,height=.18,color=col)
        ax.text(p*7.0+.31,y,f"{p*100:g}%",va="center",fontsize=11.2,weight="bold",color=col)

    ax.text(2.92,3.27,"Scale",fontsize=11.5,weight="bold",color=B)
    ax.text(3.64,3.27,"Joint market grade and distress count",fontsize=10)
    ax.text(7.29,3.27,r"$c=2$",fontsize=11.6,color=B,ha="right")
    box(ax,2.93,.90,4.38,2.10,"#F4FAF9")
    ax.text(3.09,2.75,"Identity",fontsize=12.5,weight="bold",color=T)
    ax.text(7.10,2.75,"2 distressed at every step",fontsize=9.8,color=T,ha="right")
    ax.text(5.13,2.42,"Forward · fixed-count block resampling",fontsize=9.9,ha="center",color=B)
    ax.text(5.13,1.18,"Reverse · learned identity corrections",fontsize=9.9,ha="center",color=T)
    for x,flags,label in ((3.30,(1,1,0,0),r"$F_0$"),(4.83,(1,0,1,0),r"$F_t$"),
                           (6.37,(0,0,1,1),r"$F_T$")):
        states(ax,x,1.86,flags,.178,44)
        ax.text(x+.267,1.59,label,ha="center",va="center",fontsize=10.4)
    for left,right in ((3.90,4.74),(5.43,6.28)):
        arrow(ax,left,2.10,right,2.10,B)
        arrow(ax,right,1.70,left,1.70,T)
    ax.text(2.92,.45,"Severity",fontsize=11.5,weight="bold",color=O)
    ax.text(3.85,.45,"Shared loss mode",fontsize=10)
    for i,grade in enumerate((4,1,0,5)):
        x=6.04+i*.28
        in_distress=grade<2
        box(ax,x,.28,.21,.29,"#D6F0E9" if in_distress else "#EFF3F8")
        ax.text(x+.105,.425,str(grade),ha="center",va="center",fontsize=10,
                color=T if in_distress else K)
    ax.text(5.89,.42,"Grades",ha="right",va="center",fontsize=9.1,color=G)

    C=7.70
    ax.text(C,3.15,"Conditional count RPS vs product",fontsize=10.45,weight="bold")
    ax.text(11.68,3.15,"×10⁻³",fontsize=9.6,color=G,ha="right")
    a=f.add_axes([8.84/11.9,1.66/3.90,2.86/11.9,1.24/3.90],facecolor="none")
    raw=[r for r in A("scale5") if r["comparator"]=="product"]
    d,lo,hi=np.array([[float(r[k])*1000 for k in ("delta","lo","hi")] for r in raw]).T
    a.axvline(0,ls="--",lw=.8,color=G)
    a.errorbar(d,np.arange(5),xerr=[d-lo,hi-d],fmt="o",color=B,ms=4.1,capsize=2,lw=1.2)
    a.set(yticks=np.arange(5),yticklabels=("US daily","CN daily","CN 60 min","CN daily alt.","CN 60m alt."),
          ylim=(4.52,-.55),xlim=(-13,1),xticks=(-12,-8,-4,0))
    a.tick_params(axis="y",labelsize=9.2,length=0,pad=4)
    a.tick_params(axis="x",labelsize=9.0,length=2)
    a.spines["left"].set_visible(False)

    ds=[pairs_for("marks_pairs",width=n,steps=12,ref_steps=12,paths=384,model="shared",
                  reference="independent",metric="joint_nll")["effect"] for n in (64,128)]
    ax.text(C,1.16,"Equal-marginal NLL",fontsize=10.5,weight="bold")
    s=f"{ds[0]:.5f} / {ds[1]:.5f}".replace("-","−")
    ax.text(11.67,1.16,s,fontsize=10.6,color=T,weight="bold",ha="right")
    ax.text(11.67,.91,"64 / 128 stocks",fontsize=8.9,color=G,ha="right")
    headline=read(DATA/"headline_relative.csv")
    crps=next(r for r in headline if r["metric"]=="equal_weight_crps")
    fs=[float(crps[k]) for k in ("candidate","reference")]
    ax.text(C,.59,"128-stock portfolio CRPS",fontsize=10.2,weight="bold")
    ax.text(11.67,.59,f"{fs[0]:.6f} vs {fs[1]:.6f}",fontsize=10.6,color=T,weight="bold",ha="right")
    ax.text(11.67,.34,f"{float(crps['percent_improvement']):.2f}% lower than Extended AR",
            fontsize=8.9,color=G,ha="right")
    save(f,"teaser")

def repr_effects():
    f,axs=plt.subplots(1,2,figsize=(7.6,2.55),layout="constrained")
    design=[("D3PM 7–3",("d3pm7","d3pm3")),("AR 7–3",("ar7","ar3")),("Masked 7–3",("mdlm7","mdlm3")),
            ("D3PM interaction",("d3pm_representation","ar_representation"))]
    controls=[("True fine within ordinal","true_minus_permuted_ordered"),
              ("True fine within uniform","true_minus_permuted_uniform"),
              ("Label main effect","fine_label_main"),("Kernel main effect","ordered_kernel_main"),("Interaction","fine_x_ordered")]
    for i,(ax,items) in enumerate(zip(axs,(design,controls))):
        ax.axvline(0,c=G,ls="--",lw=.7)
        for y,(name,key) in enumerate(items):
            row=(pairs_for("us_pairs",a=key[0],b=key[1],metric="count_rps") if not i else
                 pairs_for("fine_pairs",comparison=key,metric="count_rps"))
            d,lo,hi=[row[k]*1000 for k in ("effect","lo","hi")]
            ax.errorbar(d,y,xerr=[[d-lo],[hi-d]],fmt="D" if y==len(items)-1 else "o",ms=4.4,
                        color=B if not i else T,linewidth=1.25,capsize=2.0)
        ax.set(yticks=np.arange(len(items)),yticklabels=[v[0] for v in items],xlabel="Paired count RPS difference (×10⁻³)",
               title=("A  Token alphabet × backbone","B  Fixed-seven factorial")[i])
        ax.invert_yaxis()
        ax.grid(axis="x",color="#E4EAF0",linewidth=.55)
    save(f,"representation")

def scale():
    raw=A("scale5")
    labels=list(dict.fromkeys(r["panel"] for r in raw))
    f,a=plt.subplots(figsize=(7.6,3),layout="constrained")
    a.axvline(0,c=G,ls="--",lw=.85)
    tags=(("product","Product diffusion",B,"o"),("mixture2","Two-component diffusion",T,"s"),("ar","Autoregressive",O,"^"))
    for i,(key,lab,col,mark) in enumerate(tags):
        d,lo,hi=np.array([[float(select(raw,panel=k,comparator=key)[0][col]) for col in ("delta","lo","hi")] for k in labels]).T*1000
        a.errorbar(d,np.arange(len(labels))+.20*(i-1),xerr=[d-lo,hi-d],fmt=mark,ms=4.4,lw=1.2,capsize=2,
                   color=col,label=lab)
    a.set(yticks=np.arange(len(labels)),yticklabels=labels,xlabel="Coupled minus comparator conditional count RPS (×10⁻³)")
    a.set_ylim(4.49,-.49)
    a.grid(axis="x",color="#e3eaf1",linewidth=.55)
    a.legend(loc="lower left",bbox_to_anchor=(0,1.02),ncol=3,frameon=False)
    save(f,"cross_market")

def quota_figure():
    f,ax=plt.subplots(figsize=(8.1,3.02))
    ax.set(xlim=(0,8.1),ylim=(0,3.02))
    ax.axis("off")
    xloc=(.46,2.21,4.02,5.86)
    seq=((1,0,0,1,0,1),(0,1,0,1,0,1),(0,0,1,1,1,0),(0,1,0,1,1,0))
    names=(r"Observed $F_0$",r"Local block $F_1$",r"Exchange / block $F_2$",r"Uniform reset $F_3$")
    for i,x in enumerate(xloc):
        box(ax,x-.18,1.24,1.57,.86,"#F7FAFD")
        states(ax,x,1.66,seq[i],.213,47)
        ax.text(x+.56,1.36,names[i],ha="center",fontsize=8.1)
        if i==3:
            continue
        arrow(ax,x+1.38,1.85,xloc[i+1]-.23,1.85,B)
        arrow(ax,xloc[i+1]-.25,1.42,x+1.39,1.42,T)
    ax.text(.32,2.76,r"Forward process  $q(F_t \mid F_{t-1},m,c,H)$",fontsize=11,color=B,weight="bold")
    ax.text(.33,2.43,"Resample inside the same subset size. The last step is exactly uniform.",fontsize=8.85,color=G)
    ax.text(.32,.87,r"Reverse model  $K_\theta(F_{t-1}\mid F_t,m,c,H)$",fontsize=11,color=T,weight="bold")
    ax.text(.33,.53,"Predict a mixture of asset odds. Normalize by the count polynomial. Sample the required count.",fontsize=8.65)
    ax.text(.33,.24,"Every displayed state has exactly three distressed assets.",fontsize=8.45,color=G)
    save(f,"quota_bridge")

SECTOR_NAMES = {
    "A":"Agriculture","B":"Mining","C":"Manufacturing","D":"Utilities","E":"Construction",
    "F":"Wholesale and retail","G":"Transport and logistics","I":"Information services",
    "J":"Finance","K":"Real estate","M":"Research and technical services",
    "N":"Water and environmental services","P":"Education","R":"Culture and recreation","S":"Diversified",
}
SECTOR_SHORT = {"A":"Agric.","B":"Mining","C":"Mfg.","D":"Utilities","E":"Constr.",
                "F":"Retail","G":"Transp.","I":"Info.","J":"Finance","K":"Real est.",
                "M":"Tech svc.","N":"Env. svc.","P":"Educ.","R":"Culture","S":"Diversif."}

def sector_aggregation(ordered_meta, matrices, width, date):
    """Average the off-diagonal probabilities within each pair of labels."""
    reports=[]
    result=None
    for granularity in ("section","industry"):
        groups={}
        for index,r in enumerate(ordered_meta):
            code=r[granularity]
            groups.setdefault(code,[]).append(index)
        codes=sorted(groups)
        means=np.full((len(codes),len(codes)),np.nan)
        for i,left in enumerate(codes):
            for j,right in enumerate(codes[i:],i):
                l,r=np.meshgrid(groups[left],groups[right],indexing="ij")
                ok=l<r if left==right else l!=r
                k=int(ok.sum())
                before=after=delta=None
                if k:
                    before,after=(float(x[l[ok],r[ok]].mean()) for x in matrices)
                    delta=after-before
                    means[i,j]=means[j,i]=delta
                base={q[granularity]:q.get("industry_name","") for q in ordered_meta}
                names=SECTOR_NAMES if granularity=="section" else base
                reports.append(dict(width=width,date=date,granularity=granularity,
                                    left_code=left,right_code=right,left_label=names[left],right_label=names[right],
                                    left_stocks=len(groups[left]),right_stocks=len(groups[right]),
                                    distinct_pairs=k,probability_independent=before,probability_shared=after,
                                    probability_shared_minus_independent=delta))
        if granularity=="section":
            result=(codes,means)
    return result,reports

def heatmap():
    meta=A("industry_order")
    raw=[]
    info=[]
    cohort_pairs=[]
    for n in (64,128):
        with np.load(DATA/f"severity_case_{n}.npz",allow_pickle=False) as a:
            case={key:a[key] for key in ("date","independent","shared","market_return","actual_count")}
        order=sorted(range(n),key=lambda i:(meta[i]["section"],meta[i]["industry"],meta[i]["ticker"]))
        ordered_meta=[meta[i] for i in order]
        sectors=np.array([r["section"] for r in ordered_meta])
        independent=case["independent"][np.ix_(order,order)]
        shared=case["shared"][np.ix_(order,order)]
        mm=shared-independent
        np.fill_diagonal(mm,0)
        i,j=np.unravel_index(abs(mm).argmax(),mm.shape)
        date=str(case["date"])
        info.append(dict(width=n,date=date,market_return=float(case["market_return"]),
                         actual_count=int(case["actual_count"]),stock1=ordered_meta[i]["ticker"],
                         stock2=ordered_meta[j]["ticker"],shared=shared[i,j],independent=independent[i,j],
                         max_diag_shift=abs(np.diag(shared-independent)).max()))
        section,rows=sector_aggregation(ordered_meta,(independent,shared),n,date)
        cohort_pairs.extend(rows)
        raw.append((n,sectors,independent,shared,*section))

    # Separate color scales by resolution, shared across the two cohort rows.
    fig,axs=plt.subplots(2,2,figsize=(7.7,6.36),width_ratios=(1,1.2),layout="constrained")
    vmax_asset=max(np.abs(p[3]-p[2]).max()*100 for p in raw)
    vmax_sector=max(np.nanmax(np.abs(p[-1]))*100 for p in raw)
    cmap=plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E6EDF3")
    for row,(n,sectors,independent,shared,codes,means) in enumerate(raw):
        asset=100*(shared-independent)
        np.fill_diagonal(asset,np.nan)
        pair_table=100*means
        left,right=axs[row]
        mesh_a=left.pcolormesh(asset,cmap=cmap,vmin=-vmax_asset,vmax=vmax_asset,antialiased=False)
        mesh_s=right.pcolormesh(pair_table,cmap=cmap,vmin=-vmax_sector,vmax=vmax_sector,antialiased=False)
        bounds=np.r_[0,np.flatnonzero(sectors[:-1]!=sectors[1:])+1,n]
        ticks=[((lo+hi)/2,sectors[lo]) for lo,hi in zip(bounds[:-1],bounds[1:]) if hi-lo>=np.ceil(n*.04)]
        for p in bounds[1:-1]:
            for fn in (left.axhline,left.axvline):
                fn(p,color="#586D7E",alpha=.35,lw=.47)
        left.set(xticks=[p for p,_ in ticks],xticklabels=[s for _,s in ticks],
                 yticks=[p for p,_ in ticks],yticklabels=[s for _,s in ticks],
                 ylabel=f"{n}-stock cohort")
        idx=np.arange(len(codes))+.5
        right.set(xticks=idx,xticklabels=codes,yticks=idx,yticklabels=[f"{s} {SECTOR_SHORT[s]}" for s in codes])
        right.tick_params(axis="x",labelsize=8.4,length=0)
        right.tick_params(axis="y",labelsize=9.2,length=0)
        left.tick_params(axis="both",labelsize=8.8,length=0)
        for axis in (left,right):
            axis.set_aspect("equal")
            axis.invert_yaxis()
        if row==0:
            left.set_title("A  Individual stock pairs",loc="left",fontsize=11.3,weight="bold")
            right.set_title("B  Mean across sector pairs",loc="left",fontsize=11.3,weight="bold")
        else:
            left.set_xlabel("Stocks in CSRC sector order")
            right.set_xlabel("CSRC sector")
    for axset,mesh,lim in ((axs[:,0],mesh_a,vmax_asset),(axs[:,1],mesh_s,vmax_sector)):
        bar=fig.colorbar(mesh,ax=axset,orientation="horizontal",fraction=.054,pad=.04,
                        ticks=np.linspace(-lim,lim,3),format="%.2f")
        bar.set_label("Change in joint lowest-grade probability (pp)",fontsize=8.8)
        bar.ax.tick_params(labelsize=8.6)
    save(fig,"severity_heatmap")

    # Preserve the absolute probabilities used in the prior comparison.
    fig,axs=plt.subplots(2,2,figsize=(7.5,5.1),layout="constrained")
    for row,(n,sections,a,b,_,_) in enumerate(raw):
        a=a.copy();b=b.copy()
        np.fill_diagonal(a,np.nan);np.fill_diagonal(b,np.nan)
        vmax=max(np.nanmax(a),np.nanmax(b))*100
        for col,(ax,x) in enumerate(zip(axs[row],(a,b))):
            mesh=ax.pcolormesh(100*x,cmap="Blues",vmin=0,vmax=vmax,antialiased=False)
            ax.set_aspect("equal");ax.invert_yaxis()
            ax.set(xticks=[],yticks=[])
            if row==0:
                ax.set_title(("Independent modes","Shared mode")[col],fontsize=10)
            if col==0:
                ax.set_ylabel(f"{n}-stock cohort")
        bar=fig.colorbar(mesh,ax=axs[row],fraction=.04,pad=.04,format="%.1f")
        bar.set_label("Joint lowest-grade probability (%)")
    save(fig,"severity_absolute")

    for filename,rows in (("heatmap_cases.csv",info),("sector_dependence_20241125.csv",cohort_pairs)):
        with (R/filename).open("w",encoding="utf-8",newline="") as h:
            cw=csv.DictWriter(h,fieldnames=list(rows[0]))
            cw.writeheader();cw.writerows(rows)

def paired_forecast():
    f,axs=plt.subplots(1,3,figsize=(7.9,2.85),layout="constrained",sharey=True)
    choices=((64,"quota_refit3"),(64,"quota_native6"),(128,"quota_refit3"),(128,"quota_native6"))
    for i,(ax,title) in enumerate(zip(axs,("Joint NLL (×10⁻³)","Portfolio CRPS (×10⁻³)","FZ0"))):
        ax.axvline(0,lw=.78,ls="--",c=G)
        for j,(w,k) in enumerate(choices):
            if i==0:
                m="joint_nll" if k=="quota_refit3" else "native6_marks_joint_nll"
                r=pairs_for("wide_pairs",width=w,model="quota_refit3",reference="arplus",metric=m)
            else:
                r=pairs_for("wide_finance_pairs",width=w,model=k,reference="arplus",portfolio=0,level=.95,metric=("CRPS","FZ0")[i-1])
            mult=1000 if i<2 else 1
            d,lo,hi=[r[z]*mult for z in ("effect","lo","hi")]
            color,mark=STYLE[k]
            ax.errorbar(d,j,xerr=[[d-lo],[hi-d]],marker=mark,ms=4.5,capsize=2.2,color=color,lw=1.2)
        ax.set(yticks=range(4),yticklabels=[f"{w}  {'primary' if k=='quota_refit3' else 'alternate'}" for w,k in choices],xlabel=title)
        ax.grid(axis="x",color="#e3eaf1",linewidth=.55)
    axs[0].invert_yaxis()
    save(f,"joint_forecast")

def var_calibration():
    p=A("wide_finance")
    f,axs=plt.subplots(1,2,figsize=(7.6,3.1),layout="constrained",sharey=True)
    for w,ax in zip((64,128),axs):
        levels=sorted({float(r["level"]) for r in p})
        nom=100-100*np.array(levels)
        ax.plot([0,20],[0,20],ls="--",lw=.75,c=G,label="Nominal")
        for k in PLAIN:
            col,mark=STYLE[k]
            vals=[get(p,"breach",width=w,model=k,portfolio=0,level=q)*100 for q in levels]
            ax.plot(nom,vals,color=col,marker=mark,ms=3.8,lw=1.25,label=NICK[k])
        ax.set(title=f"{w} stocks",xlabel="Nominal exceedance (%)",xticks=[1,5,10,15,20])
        ax.grid(color="#e3eaf1",linewidth=.55)
    axs[0].set_ylabel("Empirical exceedance (%)")
    hh,ll=axs[1].get_legend_handles_labels()
    f.legend(hh,ll,loc="outside lower center",frameon=False,ncol=3,fontsize=7.5)
    save(f,"var_calibration")

def quality():
    p=A("wide_finance")
    d=A("wide_scores")
    labels=[]
    f,axs=plt.subplots(2,2,figsize=(7.65,4.7),layout="constrained")
    kset=("history","direct","quota_refit3","quota6","ordinary3","sequential","arplus","archive6")
    for n,w in enumerate((64,128)):
        time=A(f"wide_timing{w}")
        for j,ax in enumerate(axs[n]):
            front=[]
            for k in kset:
                val=(get(d,"value",width=w,model=k,metric="identity_nll") if j==0 else
                     get(p,"CRPS",width=w,model=k,portfolio=0,level=.95))
                if val is None:
                    continue
                tk="archived6" if k=="archive6" else k
                t=get(time,"median_ms",width=w,model=tk,batch=8,scope="standalone" if k in ("arplus","archive6") else "cold")
                if t is None:
                    continue
                col,mark=STYLE[k]
                h=ax.scatter(t,val*(1000 if j else 1),s=30,color=col,marker=mark,zorder=3,label=NICK[k])
                cached=get(time,"median_ms",width=w,model=tk,batch=8,scope="cached")
                if cached is not None:
                    ax.plot([t,cached],[val*(1000 if j else 1)]*2,color=col,lw=.70,alpha=.6)
                    ax.scatter(cached,val*(1000 if j else 1),marker=mark,s=25,edgecolors=col,facecolors="white",linewidth=.85,zorder=4)
                front.append((t,val*(1000 if j else 1)))
                if n==0 and j==1:
                    labels.append(h)
            lower=[]
            for pt0 in sorted(front):
                if not lower or pt0[1]<lower[-1][1]:
                    lower.append(pt0)
            if len(lower)>1:
                ax.plot(*zip(*lower),linewidth=.8,c=G,ls="--",zorder=1)
            ax.set(xlabel="Batch-eight milliseconds per origin",title=f"{w} stocks",
                   ylabel="Identity NLL" if j==0 else "Equal-weight CRPS (×10⁻³)")
            ax.set_xscale("log")
            ax.grid(color="#e3eaf1",linewidth=.55)
    f.legend(handles=labels,loc="outside lower center",ncol=4,fontsize=7.2,frameon=False)
    save(f,"quality_cost")

def pressure():
    rows=read(R/"pressure_summary.csv")
    f,axs=plt.subplots(2,2,figsize=(7.5,4.65),layout="constrained")
    keys=(("evidence_log","A  Conditioning event probability","Probability"),
          ("expected_count","B  Posterior distress scale","Expected distressed stocks"),
          ("es95","C  Conditional expected shortfall","Portfolio ES at 95% (%)"),
          ("ess","D  Prefix weight concentration","Effective samples (out of 256)"))
    for ax,(metric,title,label) in zip(axs.flat,keys):
        for k,col,mark in (("direct",B,"s"),("diffusion",T,"o")):
            q=[r for mode in (0,4,8,21) for r in select(rows,known=mode,model=k,metric=metric)]
            if not q:
                continue
            y=np.array([[float(r[x]) for x in ("p25","p50","p75")] for r in q])
            y=np.exp(y) if metric=="evidence_log" else y*100 if metric=="es95" else y
            x=np.arange(4)+(-.04 if k=="direct" else .04)
            ax.errorbar(x,y[:,1],yerr=[y[:,1]-y[:,0],y[:,2]-y[:,1]],color=col,marker=mark,ms=4,barsabove=True,
                        capsize=2,lw=1.15,label="Exact direct" if k=="direct" else "Quota diffusion")
        if metric=="evidence_log":
            ax.set_yscale("log")
            ax.legend(frameon=False,fontsize=7.6,loc="upper right")
        ax.set(xticks=range(4),xticklabels=[0,4,8,21],xlabel="Assets fixed to distress",title=title,ylabel=label)
        ax.grid(axis="y",color="#e4ebf0",linewidth=.55)
    save(f,"pressure_ladder")


def baseline_comparison():
    rows=read(R/"baseline_main_scores.csv")
    ref={(int(r["width"]),r["model"]):r for r in rows}
    matched = R/"matched_direct_pairs.csv"
    sensitivity = R/"mdlm_budget_summary.csv"
    if matched.is_file():
        for row in select(read(matched), metric="CRPS"):
            ref[int(row["width"]),"direct_long"]["CRPS"] = row["extended_direct"]
    if sensitivity.is_file():
        for row in select(read(sensitivity), budget=1536, stratum="all"):
            ref[int(row["width"]),"mdlm"]["conditional_count_rps"] = row["mdlm_rps"]
    skip={"quota_refit3","rc_alternate","matched6","quota3","quota6","direct","sequential"}
    metrics=(("joint_nll","Joint NLL\nAlternate Severity"),("conditional_count_rps","Conditional count RPS\nPrimary Severity"),
             ("CRPS","Equal-weight CRPS\nPrimary Severity"))
    labels={r["model"]:r["name"] for r in rows if r["model"] not in skip
            and any(r[k] for k,_ in metrics)}
    labels["ordinary3"]="Product identity D3PM"
    labels["archive6"]="Original 12-step diffusion"
    if "mdlm" in labels:
        labels["mdlm"]="Standard MDLM"
    labels["direct_long"]="Extended Direct, primary"
    labels["direct_long_native"]="Extended Direct, alternate"
    f,axs=plt.subplots(1,3,figsize=(8.35,5.0),sharey=True,layout="constrained")
    for ax,(metric,title) in zip(axs,metrics):
        ax.axvline(0,color=G,lw=.8,ls="--")
        for y,key in enumerate(labels):
            if metric=="joint_nll" and key=="direct_long":
                continue
            for width,mark,color,offset in ((64,"o",B,-.13),(128,"D",T,.13)):
                row=ref[width,key]
                if not row[metric]:
                    continue
                base=float(row[metric])
                variant="rc_alternate" if metric=="joint_nll" else "quota_refit3"
                value=float(ref[width,variant][metric])
                reduction=100*(base-value)/base
                ax.plot(reduction,y+offset,marker=mark,color=color,ms=4.2,ls="none")
        ax.set_title(title,fontsize=9.3,weight="bold")
        ax.grid(axis="y",color="#e5edf4",lw=.55)
        ax.tick_params(axis="y",length=0)
        ax.tick_params(axis="x",labelsize=8)
        ax.set_xlabel("Reduction (%)",fontsize=8.5)
    axs[0].set(yticks=list(range(len(labels))),yticklabels=list(labels.values()),
               ylim=(len(labels)-.48,-.52))
    axs[0].tick_params(axis="y",labelsize=8.5)
    handles=[plt.Line2D([],[],marker=s,color=c,linestyle="None",markersize=5,label=f"{w} stocks")
             for w,s,c in ((64,"o",B),(128,"D",T))]
    f.legend(handles=handles,loc="outside lower center",ncol=2,frameon=False)
    save(f,"baseline_comparison")


if __name__=="__main__":
    teaser(); repr_effects(); scale(); quota_figure(); heatmap()
    paired_forecast(); var_calibration(); quality(); pressure(); baseline_comparison()
