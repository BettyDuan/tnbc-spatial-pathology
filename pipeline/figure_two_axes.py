"""Figure: molecular subtype and prognosis lie on two different continuous axes (BCSS / TCGA TNBC).

Reads results/bcss/continuum and results/bcss/embedding_spaces; writes figures/bcss/continuum/two_axes.png.

    python pipeline/figure_two_axes.py
"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kruskal
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
d=pd.read_csv('results/bcss/continuum/roi_positions.csv').dropna(subset=['os_months','os_event'])
cox=pd.read_csv('results/bcss/continuum/axis_survival_cox.csv').set_index(['axis','adjusted'])
scan=pd.read_csv('results/bcss/embedding_spaces/cluster_scan.csv')
col={"Basal":"#cb181d","Her2":"#6a51a3","Normal":"#41ab5d","Luminal":"#2171b5","no PAM50":"#bdbdbd"}
sub,imm='basal_axis_UNI','PC1_readable'
fig,ax=plt.subplots(1,4,figsize=(22,5.2))
a=ax[0]
for g in ["no PAM50","Basal","Her2","Normal","Luminal"]:
    m=d.group==g
    a.scatter(d[sub][m],d[imm][m],color=col[g],s=16 if g in("Basal","no PAM50") else 50,edgecolor='k',lw=0.3,alpha=0.75 if g=="Basal" else 1,label=f"{g} (n={m.sum()})",zorder=1 if g in("Basal","no PAM50") else 3)
dd=d[d.os_event==1]; a.scatter(dd[sub],dd[imm],marker='x',color='k',s=30,lw=1.2,label=f"died (n={len(dd)})",zorder=4)
r,p=spearmanr(d[sub],d[imm])
lab=d[d.group!="no PAM50"]
kw_s=kruskal(*[x[sub] for _,x in lab.groupby('group')]).pvalue; kw_i=kruskal(*[x[imm] for _,x in lab.groupby('group')]).pvalue
a.set_xlabel(f"SUBTYPE axis: UNI basal score (out-of-fold)\nPAM50 groups differ along it: p = {kw_s:.1e}")
a.set_ylabel(f"PROGNOSIS axis: immune/stroma PC1 of readable features\n(rho 0.92 with TIL density); PAM50 differs: p = {kw_i:.2f}")
a.set_title(f"Two largely separate axes (only weakly related: Spearman rho = {r:+.2f})",fontsize=10)
a.legend(fontsize=7,loc='lower right')
for a,axis,name in [(ax[1],imm,"prognosis (immune) axis"),(ax[2],sub,"subtype (UNI basal) axis")]:
    hi=d[axis]>d[axis].median()
    for m,lbl,c in [(hi,"above median","#2171b5"),(~hi,"below median","#cb181d")]:
        KaplanMeierFitter().fit(d.os_months[m],d.os_event[m],label=f"{lbl} (deaths {int(d.os_event[m].sum())}/{m.sum()})").plot_survival_function(ax=a,ci_show=False,color=c)
    lr=logrank_test(d.os_months[hi],d.os_months[~hi],d.os_event[hi],d.os_event[~hi]).p_value
    h=cox.loc[(axis,'stage+age')]
    a.set_title(f"Survival split on the {name}\nlog-rank p = {lr:.3f};  Cox HR/SD {h['HR per SD']:.2f} ({h['95% CI']}), p = {h['p']:.3f} adj. stage+age",fontsize=9)
    a.set_xlabel("months"); a.set_ylabel("overall survival"); a.set_ylim(0.3,1.02); a.legend(fontsize=8,loc='lower left')
a=ax[3]
for sp,c in zip(["UNI","GNN","UNI+GNN"],["#636363","#e6550d","#756bb1"]):
    s=scan[scan.space==sp]; a.plot(s.k,s.silhouette,marker='o',color=c,label=f"{sp}: silhouette")
    a.plot(s.k,s['bootstrap ARI'],marker='s',ls='--',color=c,alpha=0.6,label=f"{sp}: bootstrap stability (ARI)")
a.axhline(0.25,color='k',ls=':',lw=1); a.text(8,0.26,"silhouette < 0.25: no substantial\ncluster structure (Kaufman & Rousseeuw)",ha='right',fontsize=7)
a.set_ylim(0,1); a.set_xlabel("k (k-medoids)"); a.legend(fontsize=6.5,loc='upper right')
a.set_title("No discrete clusters in any embedding space\n(silhouette 0.05-0.12; clusters unstable on resampling)",fontsize=9)
fig.suptitle("BCSS / TCGA TNBC (151 patients): molecular subtype and prognosis lie on two different continuous axes, not in discrete clusters",fontsize=11,weight='bold')
fig.tight_layout(); fig.savefig('figures/bcss/continuum/two_axes.png',dpi=140)
for axis in (imm,sub):
    hi=d[axis]>d[axis].median(); print(axis, logrank_test(d.os_months[hi],d.os_months[~hi],d.os_event[hi],d.os_event[~hi]).p_value)
