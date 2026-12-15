"""Plot saved diagnostics. Run python -m src.learning_curves first."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
T = REPORTS / "tables"
FIG = REPORTS / "figures"
INK, BLUE, RED, GOLD = "#182F49", "#14699B", "#C44727", "#997000"
BEST = "Feedforward NN | arabert"
SIZES = np.array([8995, 1941, 1930])


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DFE6EB", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)


def curve(ax, h, key, title):
    clean(ax)
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=13, pad=12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    chosen = h[h.selected].iloc[0]
    ax.axvline(chosen.step, color="#697986", ls="--", lw=1.4)
    for split, color in [("train", BLUE), ("validation", RED)]:
        values = h[split + "_" + key]
        ax.plot(h.step, values, color=color, lw=2, marker="o" if len(h)<35 else None, ms=3)
        ax.scatter(chosen.step, chosen[split + "_" + key], s=45, color=color, zorder=4, edgecolors="white")
    if key == "loss":
        low = h.loc[h.validation_loss.idxmin()]
        ax.scatter(low.step, low.validation_loss, s=130, facecolor="none", edgecolor=GOLD, linewidth=2, zorder=5)
    else:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_ylim(bottom=0)
    ax.set_xlabel(h.unit.iloc[0], color=INK)


def page(label, h, errors, matrix, number):
    fig = plt.figure(figsize=(12, 7.6), facecolor="white")
    fig.text(.06, .943, f"MSIS822    /    MODEL REVIEW                                       {number:02}   OF   43", fontsize=10, color=BLUE, weight="bold")
    fig.text(.06, .866, label.replace(" | ", "   /   "), color=INK, fontsize=21, weight="bold")
    rates = errors / SIZES
    if len(h):
        chosen = h[h.selected].iloc[0]
        low = h.loc[h.validation_loss.idxmin()]
        fig.text(.06,.803,"Training",color=BLUE,weight="bold")
        fig.text(.15,.803,"Validation",color=RED,weight="bold")
        fig.text(.275,.803,f"Dashed line   {h.unit.iloc[0]} {chosen.step} selected",color=INK)
        fig.text(.615,.803,f"Gold ring   Lowest validation loss at {low.step}",color=GOLD)
        curve(fig.add_axes([.11,.423,.35,.275]),h,"loss","Binary cross-entropy")
        curve(fig.add_axes([.60,.423,.35,.275]),h,"error","Classification error")
        fig.text(.06,.306,f"At step {chosen.step}     Train loss  {chosen.train_loss:.5f}      Validation loss  {chosen.validation_loss:.5f}      Validation macro F1  {chosen.validation_macro_f1:.4f}",color=INK,fontsize=11)
        rule = "Selected by validation macro F1. Training stopped after six epochs without improvement or at 60 epochs." if h.unit.iloc[0]=="Epoch" else "The marked step is the final fitted step. The minimum refers to the displayed checkpoints."
        fig.text(.06,.263,rule,fontsize=9.5,color=INK)
    else:
        fig.text(.06,.794,"This estimator has no recorded epoch history. The chart compares the fitted model on each split.",color=INK,fontsize=11)
        a=fig.add_axes([.135,.375,.78,.345])
        clean(a)
        a.set_title("Classification error by split",color=INK,loc="left",fontsize=13,weight="bold")
        a.set_ylim(0,max(rates)*1.32)
        a.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        bars=a.bar(["Train","Validation","Test"],rates,color=[BLUE,RED,"#527566"],width=.5)
        a.bar_label(bars,labels=[f"{v:.2%}" for v in rates],padding=5,color=INK,weight="bold")
        fig.text(.06,.268,"Training error uses the same samples the classifier saw during fitting. A small training error alone does not establish generalization.",color=INK,fontsize=9.5)
    fig.add_artist(plt.Rectangle((.055,.048),.89,.167,transform=fig.transFigure,color="#EFF4F7",zorder=-1))
    for i,split in enumerate(["TRAIN","VALIDATION","TEST"]):
        x=.075+i*.16
        fig.text(x,.171,split,fontsize=9,color=INK,weight="bold")
        fig.text(x,.116,f"{rates[i]:.2%}",fontsize=17,weight="bold",color=[BLUE,RED,INK][i])
        fig.text(x,.076,f"{errors[i]:,} / {SIZES[i]:,} wrong",fontsize=9,color=INK)
    tn,fp,fn,tp=matrix
    fig.text(.595,.171,"TEST     /     Actual  →  Predicted",fontsize=10,weight="bold",color=INK)
    fig.text(.595,.12,f"Human     →    Human  {tn:,}       AI  {fp:,}",fontsize=10,color=INK)
    fig.text(.595,.077,f"AI              →    Human  {fn:,}       AI  {tp:,}",fontsize=10,color=INK)
    return fig


def run():
    counts = pd.read_csv(T/"phase4_error_counts.csv",index_col="model")
    cm = pd.read_csv(T/"phase4_confusion_matrices.csv",index_col="model")
    h = pd.read_csv(T/"phase4_learning_curves.csv")
    assert len(counts)==43 and set(counts.index)==set(cm.index)
    assert h.model.nunique()==24 and h.groupby("model").selected.sum().eq(1).all()
    order=[BEST]+sorted(set(counts.index)-{BEST})
    with PdfPages(REPORTS/"Model_review.pdf") as pdf:
        for i,label in enumerate(order,1):
            fig=page(label,h[h.model==label],counts.loc[label].to_numpy(),cm.loc[label].to_numpy(),i)
            if label==BEST:
                fig.savefig(FIG/"phase4_arabert_learning.png",dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
    rates=counts.div(SIZES,axis=1)
    fig,axs=plt.subplots(1,3,figsize=(13,15),sharey=True,gridspec_kw={"wspace":.13})
    fig.subplots_adjust(left=.345,right=.98,bottom=.055,top=.91)
    fig.suptitle("Classification error across 43 models",color=INK,fontsize=19,weight="bold",y=.98)
    fig.text(.5,.945,"Each column uses the same scale. Lower values mean fewer incorrect predictions.",ha="center",color=INK)
    for i,(ax,title,color) in enumerate(zip(axs,["Train","Validation","Test"],[BLUE,RED,"#527566"])):
        clean(ax)
        v=rates.loc[order].iloc[:,i]
        ax.barh(order,v,color=color,height=.55)
        ax.set_title(title, color=color,weight="bold",pad=12)
        ax.set_xlim(0,rates.max().max()*1.36)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        for j,r in enumerate(v):
            ax.text(r+.006,j,f"{r:.2%}",va="center",color=INK,fontsize=8.5)
    axs[0].invert_yaxis()
    fig.savefig(FIG/"phase4_errors_all.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    run()
