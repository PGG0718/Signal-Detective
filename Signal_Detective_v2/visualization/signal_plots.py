import matplotlib.pyplot as plt


def plot_signal(time, measured, reference=None, filtered=None, title="Signal comparison"):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time, measured, label="Measured", alpha=.55)
    if reference is not None:
        ax.plot(time, reference, label="Reference", linewidth=2)
    if filtered is not None:
        ax.plot(time, filtered, label="Filtered", linewidth=1.8)
    ax.set(title=title, xlabel="Time", ylabel="Signal")
    ax.grid(True, alpha=.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_residual(time, reference, filtered):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(time, filtered - reference)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(title="Residual (filtered - reference)", xlabel="Time", ylabel="Error")
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    return fig
