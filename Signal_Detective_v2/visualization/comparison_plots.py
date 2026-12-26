import matplotlib.pyplot as plt

def plot_filter_comparison(time,measured,results,reference=None):
    fig,ax=plt.subplots(figsize=(10,5)); ax.plot(time,measured,label="Measured",alpha=.45)
    if reference is not None: ax.plot(time,reference,label="Reference",linewidth=2)
    for item in results:
        if "signal" in item: ax.plot(time,item["signal"],label=item["filter"])
    ax.set(xlabel="Time",ylabel="Signal",title="Filter comparison"); ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout(); return fig
