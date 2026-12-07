#!/usr/bin/env python3
"""Render the Full policy's training and C++ Sim2Sim architecture (PNG + SVG)."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Match these tokens to scripts/plot_ablation_report.py if its palette differs.
BLUE = '#2878B5'
ORANGE = '#D97732'
GREEN = '#36917D'
INK = '#253449'
MUTED = '#536477'
EDGE = '#D5DEE7'
BG = '#F6F8FA'


def draw(out: Path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'path', 'savefig.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(15.8, 7.3))
    fig.subplots_adjust(left=.025, right=.975, bottom=.035, top=.965)
    ax.set(xlim=(0, 16), ylim=(0, 8))
    ax.axis('off')

    def box(x, y, w, h, title, detail='', color=BLUE, face='white', fs=10.5):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle='round,pad=0.025,rounding_size=0.10',
                                    ec=color, fc=face, lw=1.25, zorder=3))
        ax.text(x+w/2, y+h*(.66 if detail else .5), title, color=INK,
                ha='center', va='center', fontsize=fs, weight='bold', zorder=4)
        if detail:
            ax.text(x+w/2, y+h*.30, detail, color=MUTED, ha='center', va='center',
                    fontsize=8.8, linespacing=1.3, zorder=4)

    def arrow(a, b, color=MUTED, dashed=False):
        ax.add_patch(FancyArrowPatch(a,b, arrowstyle='-|>', mutation_scale=12,
                     lw=1.35, color=color, linestyle='--' if dashed else '-',
                     shrinkA=0, shrinkB=0, zorder=2))

    def route(points, color=MUTED, dashed=False):
        for a,b in zip(points[:-2],points[1:-1]):
            ax.plot([a[0],b[0]],[a[1],b[1]], color=color, lw=1.35,
                    ls='--' if dashed else '-', zorder=2)
        arrow(points[-2], points[-1], color, dashed)

    def panel(x,y,w,h,num,title,sub,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=.15',
                                    fc=BG,ec=EDGE,lw=1,zorder=0))
        ax.text(x+.23,y+h-.28,num,fontsize=11,weight='bold',color=color,va='top')
        ax.text(x+.73,y+h-.26,title,fontsize=13,weight='bold',color=INK,va='top')
        ax.text(x+.73,y+h-.64,sub,fontsize=9,color=MUTED,va='top')

    ax.text(.12,7.84,'System architecture',fontsize=23,weight='bold',color=INK,va='top')
    ax.text(.14,7.34,'Unitree G1  |  29 DoF  |  Full policy: asymmetric actor–critic with explicit velocity estimation',
            fontsize=11,color=MUTED,va='top')

    panel(.12,1.00,7.45,5.98,'A','Cloud training','Isaac Lab 2.3.0 / PhysX 200 Hz',BLUE)
    panel(7.78,1.00,2.55,5.98,'B','Export','Frozen policy',ORANGE)
    panel(10.54,1.00,5.34,5.98,'C','CPU deployment','C++17 / MuJoCo Sim2Sim',GREEN)

    # Training: environment -> actor/critic, with privileged supervision isolated.
    box(.39,5.08,2.03,.90,'Parallel simulation','4,096 environments',BLUE)
    box(2.85,5.08,2.04,.90,'Observation history','5 × 96 = 480',BLUE)
    box(5.20,5.08,2.08,.90,'HIMLoco estimator','v_hat (3) + z (16)',BLUE)
    box(.39,3.23,2.03,.95,'Privileged obs.','210 dims / training only',ORANGE)
    box(2.85,3.23,2.04,.95,'Critic','Value function',ORANGE)
    box(5.20,3.23,2.08,.95,'Actor','96 + 3 + 16 → 29',BLUE)
    box(2.85,1.55,2.04,.85,'PPO update','RSL-RL 3.0.1',BLUE)
    arrow((2.42,5.53),(2.85,5.53),BLUE)
    arrow((4.89,5.53),(5.20,5.53),BLUE)
    arrow((1.40,5.08),(1.40,4.18),ORANGE)
    arrow((2.42,3.70),(2.85,3.70),ORANGE)
    arrow((6.24,5.08),(6.24,4.18),BLUE)
    ax.text(6.31,4.65,'detach(v_hat), z',fontsize=8.3,color=MUTED,va='center')
    route([(3.87,5.08),(3.87,4.63),(5.45,4.63),(5.45,4.18)],BLUE)
    ax.text(4.01,4.72,'latest frame',fontsize=8.2,color=MUTED)
    route([(1.41,5.98),(1.41,6.10),(6.24,6.10),(6.24,5.98)],ORANGE,True)
    ax.text(4.75,6.15,'body velocity supervision (training only)',fontsize=8.3,color=ORANGE,ha='center')
    arrow((3.87,3.23),(3.87,2.40),ORANGE)
    route([(6.24,3.23),(6.24,1.98),(4.89,1.98)],BLUE)
    ax.text(6.24,1.74,'policy loss',fontsize=8.3,color=MUTED,ha='center')

    # Export: both actor and estimator are part of a single ONNX graph.
    box(8.02,4.77,2.06,1.03,'PyTorch policy','Estimator + Actor',ORANGE)
    box(8.02,3.24,2.06,1.00,'policy.onnx','[1,480] → [1,29]',ORANGE)
    box(8.02,1.72,2.06,1.00,'deploy.yaml','Joint map / PD\nObservation config',ORANGE)
    route([(7.28,3.70),(7.68,3.70),(7.68,5.28),(8.02,5.28)],BLUE)
    arrow((9.05,4.77),(9.05,4.24),ORANGE)

    # Runtime: closed loop; recorder is a read-only branch.
    box(10.81,5.08,2.15,.90,'Command / FSM','GUI or --cmd-script',GREEN)
    box(13.43,5.08,2.18,.90,'Observation buffer','History + commands',GREEN)
    box(13.43,3.64,2.18,.96,'ONNX Runtime','CPU / 50 Hz',GREEN)
    box(10.81,3.64,2.15,.96,'PD + torque limits','500 Hz / joint map',GREEN)
    box(10.81,1.74,2.15,.96,'MuJoCo physics','2 ms step / 500 Hz',GREEN)
    box(13.43,1.74,2.18,.96,'Offscreen recording','--record / 50 fps',GREEN)
    arrow((12.96,5.53),(13.43,5.53),GREEN)
    arrow((14.52,5.08),(14.52,4.60),GREEN)
    arrow((13.43,4.12),(12.96,4.12),GREEN)
    arrow((11.89,3.64),(11.89,2.70),GREEN)
    arrow((12.96,2.22),(13.43,2.22),GREEN)
    route([(11.89,1.74),(11.89,1.38),(15.74,1.38),(15.74,5.75),(15.61,5.75)],GREEN)
    ax.text(13.77,1.46,'state feedback',fontsize=8.3,color=GREEN,ha='center')
    arrow((11.89,5.08),(11.89,4.60),GREEN)
    # The transfer is at the subsystem boundary: ONNX and YAML are loaded together.
    arrow((10.23,4.85),(10.65,4.85),ORANGE,True)
    ax.text(15.58,6.30,'Loads ONNX + YAML',fontsize=8.4,color=ORANGE,ha='right')

    ax.plot([.14,15.86],[.81,.81],color=EDGE,lw=1)
    arrow((.25,.48),(.72,.48),BLUE); ax.text(.83,.48,'Data / control flow',va='center',fontsize=9,color=MUTED)
    arrow((3.52,.48),(3.99,.48),ORANGE,True); ax.text(4.10,.48,'Training supervision / artifact loading',va='center',fontsize=9,color=MUTED)
    ax.text(15.83,.48,'Sim2Sim  •  No retraining for MuJoCo deployment',ha='right',va='center',fontsize=9,color=MUTED)
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):
        dest=out/f'fig0_system_architecture.{ext}'
        fig.savefig(dest,dpi=300)
        print(dest)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'docs/figures')
    draw(parser.parse_args().output_dir)
