"""Plot interpretable angle slices, full noise grids and per-angle Fig. 8 panels."""
import argparse
from pathlib import Path
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from experiments.plot import plt, METHODS, INK, SLATE, read, col, save
from experiments.angles import ANGLES, LEVELS, PROFILES, TRIALS, BLOCKS

LABELS = (("bias", "Bias of the mean direction"),
          ("sensitivity", "Sensitivity about the mean"),
          ("mean_error", "Mean angular error"))


def draw(ax, x, r, k, title, xlabel, noise_axis=False):
    for method, color, marker, label in METHODS:
        data = np.array([col(rows, k+"_"+method) for rows in r])
        if data.shape[1] > 1:
            lo,hi = np.percentile(data, [10,90], axis=1)
            ax.fill_between(x,lo,hi,color=color,alpha=.14,lw=0)
        ax.plot(x,data[:,0],marker=marker,ms=3,lw=1.6,color=color,label=label)
    ax.set_title(title,loc="left",fontsize=11)
    ax.set(xlabel=xlabel, ylabel="Angle (deg)",ylim=(0,None))
    if not noise_axis:
        ax.set_xticks([5,30,60,90,120,150,180])
        ax.set_xlim(3,182)
    ax.grid(axis="y",color="#e1e9ed")


def header(fig,title,subtitle):
    fig.text(.045,.92,title,weight="bold",fontsize=16)
    fig.text(.045,.85,subtitle,color=SLATE,fontsize=10)
    handles = [Line2D([],[],color=c,marker=m,label=l) for _,c,m,l in METHODS]
    fig.legend(handles=handles,ncol=2,loc="upper right",bbox_to_anchor=(.98, .985),fontsize=12)


def plot(path):
    blocks = read(path,"blocks")
    groups = {}
    for r in blocks:
        groups.setdefault((r["profile"],int(r["angle_deg"]),float(r["sigma_px"])),[]).append(r)
    assert len(groups) == len(PROFILES)*len(ANGLES)*len(LEVELS)
    assert all(len(val)==(BLOCKS if key[0]=="matched" else 1) for key,val in groups.items())
    data = read(path,"summary")
    by = {(r["profile"],int(r["angle_deg"]),float(r["sigma_px"])):r for r in data}
    assert set(by) == set(groups)
    for key, rows in groups.items():
        w = col(rows,"ok")
        assert int(by[key]["ok"]) == sum(w)
        for k in ("mean_error_v0","mean_error_star","gap"):
            np.testing.assert_allclose(float(by[key][k]),np.average(col(rows,k),weights=w),atol=1e-8)
    fig,axes = plt.subplots(1,3,figsize=(14,4.6))
    fig.subplots_adjust(left=.055,right=.98,top=.70,bottom=.18,wspace=.31)
    header(fig,"Translation direction  /  separation sweep",
           "1 px per frame   ·   +X translation, rotation toward +Y   ·   ratio 5   ·   First 200 trials and 10th–90th percentiles over 20 runs")
    for ax,(k,title) in zip(axes,LABELS):
        draw(ax,ANGLES,[groups["matched",a,1.] for a in ANGLES],k,title,"Separation (deg)")
    save(fig,path,"separation")
    fig, axes = plt.subplots(2,2,figsize=(11.5,8))
    fig.subplots_adjust(left=.078,right=.97,top=.83,bottom=.10,hspace=.49,wspace=.23)
    fig.text(.06,.938,"Mean error by angle and flow noise",size=17,weight="bold")
    fig.text(.06,.89,"Upper panels use 4,000 trials per cell, lower panels use 200. Only valid pairs contribute. Vertical scales differ.",color=SLATE)
    for row,p in enumerate(("matched","unit_rates")):
        for j,(key,c,m,label) in enumerate(METHODS):
            ax = axes[row,j]
            ax.set_title(("Ratio 5" if row==0 else "Both speeds 1, one-second rate") + "   /   " + label,loc="left",size=11)
            for s,color,mark in zip((.1,.5,1.,1.5,2.),("#513882","#235fac","#087765","#be7402","#ae2b41"),("o","v","s","^","D")):
                y = [float(by[p,a,s]["mean_error_"+key]) for a in ANGLES]
                ax.plot(ANGLES,y,marker=mark,color=color,lw=1.55,ms=3,markevery=3,label=f"{s:g} px")
            ax.set(xlabel="Separation (deg)",ylabel="Mean error (deg)",xlim=(3,182),xticks=[5,30,60,90,120,150,180],ylim=(0,None))
            ax.grid(axis="y",color="#e1e9ed")

    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=5,bbox_to_anchor=(.5,-.008))
    save(fig,path,"profiles")
    with PdfPages(path/"all_angles.pdf") as pdf:
        for a in ANGLES:
            fig,axes = plt.subplots(1,2,figsize=(11.5,4.85))
            fig.subplots_adjust(left=.08,right=.965,bottom=.16,top=.71,wspace=.29)
            header(fig,f"Figure 8 protocol   /   {a}° separation",
                   "50 points   ·   ratio 5   ·   First 200 trials and 10th–90th percentiles over 20 runs")
            for ax,(k,title) in zip(axes,LABELS):
                draw(ax,LEVELS,[groups["matched",a,s] for s in LEVELS],k,title,"Flow noise SD (pixels / frame)",True)
            pdf.savefig(fig)
            plt.close(fig)
    with (path/"report.txt").open("w") as f:
        for p in PROFILES:
            subset = [r for r in data if r['profile']==p and float(r['sigma_px'])>0]
            print(p,"valid",sum(col(subset,"ok")),"of",sum(col(subset,"attempted")),file=f)
            for k,_ in LABELS:
                print(k, int(sum(col(subset,k+"_v0") < col(subset,k+"_star"))),"of",len(subset),file=f)
            for s in (.1,.5,1.,1.5,2.):
                print("px",s,file=f)
                for k in ("mean_error_v0","mean_error_star","corr_error"):
                    y=col([by[p,a,s] for a in ANGLES],k)
                    print(k,round(min(y),5),ANGLES[np.argmin(y)],round(max(y),5),ANGLES[np.argmax(y)],file=f)
        print("angle bias0 bias* sens0 sens* mean0 mean* corr_norm corr_y corr_z",file=f)
        for a in ANGLES:
            r=by["matched",a,1.]
            print(a,*(round(float(r[k]),5) for k in "bias_v0 bias_star sensitivity_v0 sensitivity_star mean_error_v0 mean_error_star corr_error corr_y corr_z".split()),file=f)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results/angles"))
    plot(parser.parse_args().out)
