#!/usr/bin/env python3
"""Render v2 frozen CSVs with v1.1 publication-style palette. No training or simulation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

P=argparse.ArgumentParser(); P.add_argument('--results',type=Path,required=True); P.add_argument('--output',type=Path,required=True); a=P.parse_args()
O=a.output; O.mkdir(parents=True,exist_ok=True)
import subprocess
from matplotlib.text import Text
font=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC'],text=True).strip()
font_manager.fontManager.addfont(font)
boldfont=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC:style=Bold'],text=True).strip()
font_manager.fontManager.addfont(boldfont)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.axisbelow':True,'figure.facecolor':'white','axes.facecolor':'white','axes.unicode_minus':False,'legend.frameon':False,'text.color':'#253449','axes.labelcolor':'#253449','xtick.color':'#253449','ytick.color':'#253449'})
colors=['#2555A4','#AB4A0B','#A0274D','#00745F','#654694']; muted='#4b5563'; policies=['BaselineV2','AmpFull','AmpNoSym','V1.1']; C=dict(zip(policies,colors)); styles=['-','--','-.',':']
def read(n): return pd.read_csv(a.results/(n+'.csv'))
def save(f,n):
 for t in f.findobj(Text): t.set_fontproperties(font_manager.FontProperties(fname=boldfont if t.get_fontweight() in ('bold','heavy',700,800) else font,size=t.get_fontsize(),weight=t.get_fontweight()))
 f.savefig(O/n,dpi=300,facecolor='white'); plt.close(f); print(n)
def title(f,t,s):
 f.suptitle(t,x=.09,y=.98,ha='left',va='top',fontweight='bold',fontsize=20); f.text(.09,.875,s,color=muted,fontsize=11,va='top')
def grid(ax): ax.grid(axis='y',alpha=.22)
def legend(f,ax,n=3): f.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.085,.835),ncol=n,fontsize=12)
# curriculum: all three H3 policies, raw points, original update indices.
d=read('h3_training_curves'); assert set(d.policy)==set(policies[:3]); f,axs=plt.subplots(1,2,figsize=(12,4.9),sharey=True); f.subplots_adjust(left=.09,right=.97,top=.70,bottom=.16,wspace=.23)
title(f,'平移与偏航课程训练曲线','H3 三组独立训练 · seed 42 · 4096 环境 · 3500 次迭代')
for ax,field,t in zip(axs,['xy_level','yaw_level'],['平移课程（XY）','偏航课程（Yaw）']):
 for p,ls in zip(policies,styles):
  q=d[d.policy==p].dropna(subset=[field]).sort_values('iteration');
  if len(q): ax.plot(q.iteration,q[field],color=C[p],ls=ls,lw=2,label=p)
 ax.set(title=t,xlabel='训练迭代索引',ylim=(-.4,10.5),xlim=(0,3500),yticks=range(0,11,2)); grid(ax)
axs[0].set_ylabel('课程等级'); legend(f,axs[0]); save(f,'curriculum_cn.png')
# paired energy; preserve original two metrics, add no new calculations.
d=read('forward_13_cot_torque'); order=list(d[d.policy=='BaselineV2'].case); assert len(order)==13
names=['前进','负载','摩擦','PD 增益','延迟 10','延迟 20','速度扰动','外力推扰','粗糙地形','慢跑','100 N','150 N','200 N']; f,axs=plt.subplots(2,1,figsize=(13,7),sharex=True); f.subplots_adjust(left=.09,right=.98,top=.735,bottom=.16,hspace=.34)
title(f,'13 种前进工况机械能效对照','BaselineV2 / AmpFull · 同指令配对，实际速度存在差异')
for ax,metric,t in zip(axs,['cot','torque_rate_rms'],['机械 CoT（无量纲）','力矩变化率 RMS（N·m/s）']):
 for i,p in enumerate(policies[:2]):
  q=d[d.policy==p].set_index('case').reindex(order); vals=q[metric].where(q.time_complete==True); assert vals.notna().all(); ax.bar(np.arange(13)+(i-.5)*.36,vals,.34,color=C[p],label=p)
 ax.set_title(t,loc='left'); grid(ax); ax.set_xlim(-.65,12.65)
axs[-1].set_xticks(range(13),names,rotation=30,ha='right'); legend(f,axs[0],2); f.text(.09,.035,'机械 CoT 不代表电池能耗；柱高为原始工况指标。',color=muted,fontsize=10); save(f,'forward_13_cn.png')
# 84 case matrix: each axis in native units, not normalized or combined.
d=read('matrix_84'); order=list(d[d.policy=='BaselineV2'].case); assert len(d)==84 and len(order)==21
names=['前进','后退','左移','右移','转向','负载','低摩擦','低增益','10 ms','20 ms','速度扰动','外力推扰','粗糙地形','慢跑','高速转向','原地转向','侧移','快速后退','100 N','150 N','200 N']; f,axs=plt.subplots(3,1,figsize=(15,9),sharex=True); f.subplots_adjust(left=.10,right=.92,top=.81,bottom=.18,hspace=.50)
title(f,'MuJoCo 84 工况速度跟踪矩阵','4 策略 × 21 工况 · 机身坐标系三轴 RMSE · × 表示提前终止')
for ax,field,t in zip(axs,['rmse_vx','rmse_vy','rmse_wz'],['前向速度 vx（m/s）','横向速度 vy（m/s）','偏航角速度 wz（rad/s）']):
 q=d.set_index(['policy','case']).reindex(pd.MultiIndex.from_product([policies,order])); v=q[field].to_numpy().reshape(4,21); im=ax.imshow(v,aspect='auto',interpolation='none',cmap=plt.get_cmap('YlOrRd').with_extremes(bad='#e5e7eb'),vmin=0); f.colorbar(im,ax=ax,fraction=.023,pad=.015); ax.set_yticks(range(4),policies); ax.set_title(t,loc='left',fontsize=13,pad=9); ax.set_xticks(np.arange(-.5,21-.5),minor=True); ax.set_yticks(np.arange(-.5,4-.5),minor=True); ax.grid(which='minor',color='white',lw=.85); ax.tick_params(which='both',length=0)
 for r,c in np.ndindex(v.shape):
  x=v[r,c]; text=f'{x:.2f}' if np.isfinite(x) else 'N/A'; color='white' if np.isfinite(x) and im.norm(x)>.69 else '#17202a'; ax.text(c,r,text,ha='center',va='center',fontsize=8.2,color=color)
  if not bool(q.iloc[r*21+c].time_complete): ax.text(c+.38,r-.32,'×',ha='center',va='center',fontsize=10,color=color,weight='bold')
 for edge in [4.5,11.5,12.5,17.5]: ax.axvline(edge,color='#344054',lw=1.2)
axs[-1].set_xticks(range(21),names,rotation=40,ha='right',fontsize=10); f.text(.10,.035,'各面板保留独立物理单位与色阶；提前终止工况保留原记录指标。',color=muted,fontsize=10); save(f,'matrix_84_tracking_heatmap.png')
# H4: five core tests and the explicitly selected forward gait case.
d=read('h4_checkpoint_windows'); q=d[(d.window=='steady')]; keys=sorted(q.checkpoint.unique()); assert len(keys)==4
f,axs=plt.subplots(1,2,figsize=(13,5.7)); f.subplots_adjust(left=.09,right=.97,top=.72,bottom=.16,wspace=.28); title(f,'H4-B 四检查点异常步态诊断','2–10 s 稳态窗口 · 500 Hz 接触数据 · 检查点编号沿用冻结记录')
core=['backward_0p3','left_0p2','right_0p2','yaw_pos_0p5','yaw_neg_0p5']; labels=['后退 0.3','左移 0.2','右移 0.2','偏航 +0.5','偏航 −0.5']; ax=axs[0]
for i,(k,t) in enumerate(zip(core,labels)):
 v=q[q.case==k].set_index('checkpoint').reindex(keys).completion_pct; assert v.notna().all(); ax.plot(range(4),v,color=colors[i],marker='o',lw=1.8,label=t)
ax.axhline(30,color=muted,ls='--',lw=1); ax.text(2.95,30.8,'30% 门槛',ha='right',fontsize=10); ax.set(title='五项核心工况',ylabel='有符号速度完成率（%）',ylim=(min(-2,q[q.case.isin(core)].completion_pct.min()-3),42)); ax.legend(ncol=2,loc='upper left',fontsize=9); grid(ax)
ax=axs[1]; z=q[q.case=='forward_0p5'].set_index('checkpoint').reindex(keys)
for i,(field,t,col) in enumerate([('verified_switches_60ms','有效支撑切换',colors[3]),('synchronous_complete_hops','双足同步跳跃',colors[2])]):
 bars=ax.bar(np.arange(4)+(i-.5)*.35,z[field],.33,color=col,label=t); ax.bar_label(bars,fmt='%.0f',padding=3,fontsize=10)
ax.set(title='前进 0.5 m/s 步态事件',ylabel='次数 / 8 s',ylim=(0,36)); ax.legend(loc='upper right',fontsize=10); grid(ax)
for ax in axs: ax.set_xticks(range(4),[str(k) for k in keys]); ax.set_xlabel('检查点编号')
save(f,'gait_cn.png')
# Observation diagram: v1.1 architecture script's visual tokens.
f,ax=plt.subplots(figsize=(12,5.4)); f.subplots_adjust(left=.04,right=.96,top=.78,bottom=.07); ax.set(xlim=(0,12),ylim=(0,5)); ax.axis('off'); title(f,'v2 观测与部署接口契约','部署仅使用 Actor 与速度估计器；Critic 和 AMP 判别器仅训练期使用')
def box(x,y,w,h,t,sub,col):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03,rounding_size=.10',fc='white',ec=col,lw=1.25)); ax.text(x+w/2,y+h*.65,t,ha='center',va='center',weight='bold',fontsize=12); ax.text(x+w/2,y+h*.28,sub,ha='center',va='center',color=muted,fontsize=10)
for i,(t,sub) in enumerate([('角速度','3D'),('重力投影','3D'),('速度指令','3D'),('相对关节位置','29D'),('关节速度','29D'),('上次动作','29D')]): box(.12+i*1.98,3.85,1.8,.85,t,sub,'#2878B5')
ax.text(6,3.52,'96D × 5 帧 = 480D   ·   term-major   ·   最旧帧在前   ·   首帧回填',ha='center',fontsize=12)
box(.18,2.02,3.3,1.10,'速度估计器','480D → 3D 速度 + 16D latent','#2878B5'); box(4.35,2.02,3.3,1.10,'Actor','最新 96D + 3D + 16D = 115D','#2878B5'); box(8.52,2.02,3.3,1.10,'ONNX 输出','29D 动作 · 50 Hz','#36917D')
for x in [3.48,7.65]: ax.annotate('',xy=(x+.84,2.57),xytext=(x,2.57),arrowprops=dict(arrowstyle='-|>',color=muted,lw=1.4))
box(.18,.27,5.55,1.12,'Critic · 213D','特权状态、足端接触、地形、域随机化','#D97732'); box(6.27,.27,5.55,1.12,'AMP · 154D','2 × (q29 + qdot29 + 关键点12 + 线速3 + 角速3 + 高度1)','#D97732'); save(f,'observation_contract.png')
