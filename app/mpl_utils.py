"""Aides matplotlib : canevas redessiné à chaque changement de thème."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from .theme import C


class MplCanvas(FigureCanvas):
    """Canevas qui se redessine via draw_fn(fig) (appelé aussi au changement de thème)."""

    def __init__(self, draw_fn=None):
        super().__init__(Figure(dpi=100))
        self.draw_fn = draw_fn
        self.setMinimumHeight(300)

    def set_draw(self, fn):
        self.draw_fn = fn
        self.redraw()

    def redraw(self):
        fig = self.figure
        fig.clear()
        fig.set_facecolor(C["surface"])
        fig.set_layout_engine("constrained")
        if self.draw_fn:
            try:
                self.draw_fn(fig)
            except Exception as e:
                message(fig, f"Impossible de tracer ce graphique :\n{e}")
        self.draw_idle()


def style_ax(ax, grid=True):
    ax.set_facecolor(C["surface"])
    for sp in ax.spines.values():
        sp.set_color(C["border"])
    ax.tick_params(colors=C["muted"], labelsize=9)
    ax.xaxis.label.set_color(C["muted"])
    ax.yaxis.label.set_color(C["muted"])
    if grid:
        ax.grid(True, color=C["border"], linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, color=C["text"], fontsize=10, fontweight="bold", loc="left")


def message(fig, text):
    fig.clear()
    fig.set_facecolor(C["surface"])
    fig.text(0.5, 0.5, text, ha="center", va="center", color=C["muted"], fontsize=12)


def legend(ax, **kw):
    leg = ax.legend(frameon=False, **kw)
    for t in leg.get_texts():
        t.set_color(C["text"])
    return leg
