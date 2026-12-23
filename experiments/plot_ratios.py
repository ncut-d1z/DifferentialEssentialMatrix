"""One 500-trial run with pointwise replication bands. Separate pooled results."""
import argparse
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D
from .plot import METHODS, SLATE, plt, col, read, save


def draw(out, use_pooled):
    rows = (read(out, "pooled") if use_pooled else
            [r for r in read(out,"blocks") if r["block"] == "0"])
    x = col(rows,"ratio")
    bands = read(out, "percentiles")
    np.testing.assert_array_equal(x, col(bands,"ratio"))
    w = (("omega", "#6646a4", "^", r"$\omega$"),)
    fig, grid = plt.subplots(2, 2, figsize=(11.6, 8))
    fig.subplots_adjust(left=.085, right=.97, top=.80, bottom=.095, hspace=.45, wspace=.23)
    fig.text(.055,.939,"Translation and rotation  /  1 px per frame",weight="bold",size=17)
    info = ("Pooled valid trials from 20 × 500 draws" if use_pooled else
            "Run 1 (500 draws)   ·   Shading: P10–P90 of 20 runs")
    fig.text(.055,.88,"+Y translation   ·   +X rotation at 1° per frame   ·   50 points   ·   "+info,color=SLATE)
    fig.legend(handles=[Line2D([],[],color=c,marker=m,label=l) for _,c,m,l in METHODS+w],
               ncol=3,loc="upper right",bbox_to_anchor=(.98,.986),fontsize=12)
    for j,(methods, title) in enumerate(((METHODS,"Translation"),(w,"Rotation"))):
        for i,(metric, name) in enumerate((("bias_","bias of the vector mean"),
                                           ("mean_error_","mean angular error"))):
            ax=grid[i,j]
            ax.set_title(title+"  /  "+name,loc="left",fontsize=11)
            for k,c,m,_ in methods:
                f=metric+k
                if not use_pooled:
                    ax.fill_between(x,col(bands,f+"_p10"),col(bands,f+"_p90"),color=c,alpha=.15,lw=0)
                ax.plot(x,col(rows,f),color=c,marker=m,ms=3.5,lw=1.6)
            ax.set_xscale("log")
            ticks = [.25,.5,1,1.5,2.5,5,7.5,10]
            ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.set_xlim(.23,10.6)
            ax.set_ylabel("Angle (deg)")
            if j == 0:
                ax.set_yscale("log")
                ax.set_ylabel("Angle (deg, log scale)")
            else:
                ax.set_ylim(bottom=0)
            if i:
                ax.set_xlabel("Center image-speed ratio (log scale)")
            ax.grid(axis="y",color="#e1e9ed")
            for r in (1,5):
                ax.axvline(r,color=SLATE,lw=.7,ls="--",alpha=.4)
    save(fig,out,"pooled" if use_pooled else "ratios")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("results/ratios"))
    out=p.parse_args().out
    for use_pooled in (False,True):
        draw(out,use_pooled)
