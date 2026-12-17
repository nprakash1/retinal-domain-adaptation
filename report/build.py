"""Build every figure and table in the report from results/.

    python report/build.py

Then compile report/source/main.tex. Run python verify_report.py to check the numbers in its text.
"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
REPO="results/"; OUT="report/source/"
NETS={"resnet18":"ResNet-18","convnext_tiny":"ConvNeXt-Tiny","swin_tiny":"Swin-Tiny"}; SHORT={"resnet18":"ResNet","convnext_tiny":"ConvNeXt","swin_tiny":"Swin"}
BLUE,ORANGE,VIOLET,AQUA,INK,MUTED="#257de0","#f47230","#6a4ce2","#00b894","#222222","#6b6b6b"
plt.rcParams.update({"font.family":"Times New Roman","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9a9a","axes.linewidth":.6,"xtick.color":INK,"ytick.color":INK,"axes.grid":True,"axes.grid.axis":"y","grid.color":"#e6e6e6","grid.linewidth":.6,"axes.axisbelow":True,"pdf.fonttype":42,"xtick.major.size":0,"ytick.major.size":0})
m=pd.read_csv(REPO+"metrics.csv"); c=pd.concat([pd.read_csv(REPO+f) for f in ["calibration.csv","matched_probe.csv"]]); p=pd.read_csv(REPO+"probe_features.csv"); r=pd.read_csv(REPO+"robustness.csv")
M=m.drop_duplicates(["net","seed","patients","fold","method","domain"]).groupby(["domain","net","patients","method"])[["balanced","auc"]].mean()*100
C=c.groupby(["domain","net","patients","method","mode"])[["ba","auc","brier","ece"]].mean(); N=[10,25,50,100,250]
def line(ax,x,y,col,mk,ls="-",**k): ax.plot(x,y,color=col,marker=mk,ms=4.6,lw=1.6,ls=ls,mec="white",mew=.7,**k)
STY={"linear":(AQUA,"o","Linear probe"),"full":(ORANGE,"^","Full tuning"),"distill":(VIOLET,"s","Distillation"),"rank":(BLUE,"D","Ranking")}
def legend(f,ax,n,y=-.01,gap=2,size=2.2,**k): h,l=ax.get_legend_handles_labels(); f.legend(h,l,loc="lower center",ncol=n,frameon=False,bbox_to_anchor=(.5,y),handlelength=size,columnspacing=gap,**k)
SMALL={"font.size":7.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"xtick.major.pad":2,"ytick.major.pad":2}
# Figure 1: the same runs under two metrics
f,A=plt.subplots(2,3,figsize=(6.9,2.70),sharex=True,sharey="row")
for j,net in enumerate(NETS):
    for i,(v,lab) in enumerate([("balanced","BA (%)"),("auc","AUROC (%)")]):
        ax=A[i,j]; d=M.loc["target",net][v].unstack("method").loc[N]
        ax.axhline(d["original"].iloc[0],color=MUTED,lw=1.2,ls=(0,(4,2)),label="Original model")
        for k in ["linear","full","distill"]: line(ax,range(5),d[k],STY[k][0],STY[k][1],label=STY[k][2])
        if i==0: ax.set_title(NETS[net],fontsize=10)
        else: ax.set_xticks(range(5),N); ax.set_xlabel("Labeled target patients")
        if j==0: ax.set_ylabel(lab)
A[0,0].set_yticks([70,75,80,85]); A[1,0].set_yticks([86,88,90,92]); f.tight_layout(rect=(0,.07,1,1),h_pad=.8,w_pad=1); legend(f,A[0,0],4); f.savefig(OUT+"metrics.pdf"); plt.close(f)
# Figure 2: one set of scores, three decision rules
with plt.rc_context(SMALL):
    f,A=plt.subplots(1,3,figsize=(3.3,1.62),sharey=True)
    for ax,net in zip(A,NETS):
        d=C.loc["target",net,100].ba.unstack("mode")*100
        for k in ["linear","full","distill","rank"]: line(ax,range(3),d.loc[k,["fixed","threshold","affine"]],STY[k][0],STY[k][1],label=STY[k][2])
        ax.set_xticks(range(3),["Default","Cutoff","Affine"],fontsize=7); ax.set_xlim(-.35,2.35); ax.set_title(NETS[net],fontsize=8,pad=3); [l.set(lw=1.2,ms=3.8) for l in ax.lines]
    A[0].set_ylabel("Target BA (%)",labelpad=2); f.tight_layout(rect=(0,.08,1,1),w_pad=.5,pad=.2); legend(f,A[0],4,-.04,.9,1.6,handletextpad=.4); f.savefig(OUT+"rules.pdf"); plt.close(f)
# Figure 3: source accuracy of fully tuned models
with plt.rc_context(SMALL):
    f,A=plt.subplots(1,3,figsize=(3.3,1.62),sharey=True)
    for ax,net in zip(A,NETS):
        a=M.loc["source",net].balanced.unstack("method").loc[N]; b=M.loc["source_recalibrated",net].balanced.unstack("method").loc[N]
        ax.axhline(a["original"].iloc[0],color=MUTED,lw=1.1,ls=(0,(4,2)),label="Original model")
        line(ax,range(5),a["full"],ORANGE,"^",label="Inherited cutoff"); line(ax,range(5),b["full"],BLUE,"D",label="New cutoff")
        ax.set_xticks([0,2,4],[10,50,250]); ax.get_xticklabels()[0].set_ha("left"); ax.get_xticklabels()[2].set_ha("right"); ax.set_title(NETS[net],fontsize=8,pad=3); [l.set(lw=1.2,ms=3.8) for l in ax.lines]
    A[1].set_xlabel("Labeled target patients",labelpad=1); A[0].set_ylabel("Source BA (%)",labelpad=2); f.tight_layout(rect=(0,.1,1,1),w_pad=.5,pad=.2); legend(f,A[0],3,-.035,1.2); f.savefig(OUT+"source.pdf"); plt.close(f)
# Tables
def tab(name,rows): open(OUT+name+".tex","w").write("\n".join(rows)+"\n")
o=lambda x:f"{x:.1f}"
R=r.groupby(["net","recipe"])[["clean","damaged","external"]].mean()*100
tab("t_damage",[(SHORT[n] if k=="standard" else "")+" & "+("Base" if k=="standard" else "Damage")+" & "+" & ".join(o(x) for x in R.loc[n,k])+r" \\" for n in NETS for k in ["standard","damage"]])
names=[("original","Original"),("threshold","New cutoff only"),("partial","Partial tuning"),("full","Full tuning"),("hard","Hard replay"),("distill","Distillation"),("linear","Linear probe")]
T=M.loc["target"].xs(100,level="patients"); best={(n,v):T.loc[n][v].loc[[k for k,_ in names]].round(1).max() for n in NETS for v in ["balanced","auc"]}
cell=lambda n,k,v:(r"\textbf{%s}"%o(T.loc[(n,k),v]) if round(T.loc[(n,k),v],1)==best[n,v] else o(T.loc[(n,k),v]))
tab("t_main",[l+" & "+" & ".join(cell(n,k,v) for v in ["balanced","auc"] for n in NETS)+r" \\" for k,l in names])
g=lambda d,n,b,mode,v="ba":(C.loc[(d,n,b,"linear",mode),v]-C.loc[(d,n,b,"full",mode),v])*100
tab("t_gap",[(SHORT[n] if b==50 else "")+f" & {b} & "+" & ".join(f"${x:+.1f}$" for x in [g("target",n,b,"fixed"),g("target",n,b,"threshold"),g("target",n,b,"affine"),g("target",n,b,"fixed","auc")])+r" \\"+(r"[2pt]" if b==250 and n!="swin_tiny" else "") for n in NETS for b in [50,100,250]])
tab("t_match",[(SHORT[n] if k=="original" else "")+f" & {STY[k][2] if k in STY else 'Original'} & "+" & ".join(o(C.loc[(d,n,100,k,"affine"),v]*100) for d,v in [("source","ba"),("target","ba"),("target","auc")])+r" \\"+(r"[2pt]" if k=="linear" and n!="swin_tiny" else "") for n in NETS for k in ["original","full","distill","rank","linear"]])
p["feat"]=np.where(p.seed.astype(str)=="imagenet","imagenet","aptos"); F=p.groupby(["net","feat","patients"]).ba.mean()*100
tab("t_inet",[(SHORT[n] if k=="imagenet" else "")+" & "+("ImageNet" if k=="imagenet" else "APTOS")+" & "+" & ".join(o(F[n,k,b]) for b in N)+r" \\" for n in NETS for k in ["imagenet","aptos"]])
W=lambda k,d:M.loc[(d,"resnet18",100,k),"balanced"]
tab("t_replay",[f"{a} & {b} & {o(W(k,'source'))} & {o(W(k,'source_recalibrated'))} & {o(W(k,'target'))}"+r" \\" for a,b,k in [(16,1,"buffer16"),(64,1,"buffer64"),(128,1,"distill"),(256,1,"buffer256"),(128,0.25,"weight025"),(128,4,"weight4")]])
I=pd.read_csv(REPO+"intervals_report.csv").set_index(["domain","metric","left","right","net"])
rows=[]
for i,(lab,d,v,a,b) in enumerate([("Target BA, full $-$ original","target","ba","full","original"),("Target AUROC, full $-$ original","target","auc","full","original"),("Target BA, probe $-$ full","target","ba","linear","full"),("Target AUROC, probe $-$ full","target","auc","linear","full"),("Source BA, full $-$ original, inherited cutoff","source","ba","full","original"),("Source BA, full $-$ original, new cutoff","source_recalibrated","ba","full","original"),("Source AUROC, full $-$ original","source","auc","full","original")]):
    x=[I.loc[(d,v,a,b,n)] for n in NETS]
    rows.append(lab+" & "+" & ".join(f"${k.difference:+.2f}$ $[{k.lower:.2f}, {k.upper:.2f}]$" for k in x)+r" \\"+("[2pt]" if i in (1,3) else ""))
tab("t_ci",rows)
# Messidor-2 and severity
X=pd.read_csv(REPO+"messidor2.csv"); X=X[X.patients.isin([0,100])].groupby(["net","method","mode"])[["ba","auc"]].mean()*100
tab("t_third",[(SHORT[n] if k=="original" else "")+f" & {l} & {o(X.ba[n,k,'shipped'])} & {o(X.ba[n,k,'new cutoff'])} & {o(X.auc[n,k,'shipped'])}"+r" \\"+(r"[2pt]" if k=="linear" and n!="swin_tiny" else "") for n in NETS for k,l in [("original","Original"),("threshold","DeepDRiD cutoff"),("linear","Linear probe")]])
S=pd.read_csv(REPO+"severity.csv").set_index(["metric","cohort","net","method","grade"]).value.sort_index(); H=["DeepDRiD","Messidor-2"]
flag=lambda h,n,k,g:o(S["rate",h,n,k,g] if g else 100-S["rate",h,n,k,g])
tab("t_grade",[(SHORT[n] if k=="original" else "")+f" & {l} & "+" & ".join(flag(H[0],n,k,g) for g in range(5))+r" \\"+(r"[2pt]" if k=="full" and n!="swin_tiny" else "") for n in NETS for k,l in [("original","Original"),("linear","Linear probe"),("full","Full tuning")]])
with plt.rc_context(SMALL):
    f,A=plt.subplots(1,3,figsize=(3.3,1.78),sharey=True)
    for ax,net in zip(A,NETS):
        for h,col,mk in [(H[0],BLUE,"o"),(H[1],ORANGE,"^")]:
            for k,ls,l in [("original",(0,(4,2)),"original"),("linear","-","probe")]: line(ax,range(4),S["auc",h,net,k].loc[[1,2,3,4]],col,mk,ls,label=f"{h}, {l}")
        ax.set_xticks(range(4),["1","2","3","4"]); ax.set_title(NETS[net],fontsize=8,pad=3); ax.set_ylim(50,101); [l.set(lw=1.2,ms=3.8) for l in ax.lines]
    A[1].set_xlabel("Retinopathy grade",labelpad=1); A[0].set_ylabel("AUROC against grade 0 (%)",labelpad=2); f.tight_layout(rect=(0,.17,1,1),w_pad=.5,pad=.2); legend(f,A[0],2,-.035,1.6,labelspacing=.2); f.savefig(OUT+"grades.pdf"); plt.close(f)
