import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def show_frames(rows, labels, ts=None, path=None):
    """rows: list of frame lists (one list per method), each frame an (H, W) tensor."""
    n_cols = len(rows[0])
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(1.6 * n_cols, 1.7 * len(rows)),
                             squeeze=False)
    for i, (frames, label) in enumerate(zip(rows, labels)):
        for j, f in enumerate(frames):
            f = f.detach().cpu()
            ax = axes[i, j]
            ax.imshow(f / f.max().clamp_min(1e-12), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0 and ts is not None:
                ax.set_title(f"t={ts[j]:.2f}", fontsize=8)
            if j == 0:
                ax.set_ylabel(label, fontsize=9)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    plt.show()

def show_video(rows, labels, ts=None, interval=100, path=None):
    """rows: list of frame lists; each frame is an (H, W) tensor."""
    n_rows = len(rows)
    n_frames = len(rows[0])

    fig, axes = plt.subplots(n_rows, 1, figsize=(5, 3 * n_rows), squeeze=False)
    images = []

    for i, (frames, label) in enumerate(zip(rows, labels)):
        first = frames[0].detach().cpu()
        im = axes[i, 0].imshow(first, cmap="gray", animated=True)
        axes[i, 0].set_ylabel(label)
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])
        images.append(im)

    def update(frame_idx):
        for i, frames in enumerate(rows):
            image = frames[frame_idx].detach().cpu()
            images[i].set_data(image)

        title = f"t={ts[frame_idx]:.2f}" if ts is not None else f"Frame {frame_idx}"
        fig.suptitle(title)
        return images

    anim = FuncAnimation(
        fig, update, frames=n_frames, interval=interval, blit=False
    )

    if path:
        # Requires: pip install pillow
        anim.save(path, writer="pillow", fps=1000 / interval)

    plt.tight_layout()
    plt.show()
    return anim