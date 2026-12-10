"""Render measured velocity dispersion and an illustrative three-node graph."""
from pathlib import Path
import argparse
import json, statistics, shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
out=Path(__file__).parent
parser=argparse.ArgumentParser()
parser.add_argument('--results-root', type=Path, required=True)
base=parser.parse_args().results_root
# Copy sources beside the figures for provenance.
for src,dst in [(base/'sherlock_D/results/synchronization/metrics.json','velocity_step1.json'),(base/'sherlock_D/results/synchronization_grid025/metrics.json','velocity_step025.json')]:
 shutil.copyfile(src,out/dst)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
for name,label,color in [('learned','Input-dependent frequencies','#247568'),('zero','Zero frequencies','#bd5937')]:
 for filename,style in [('velocity_step1.json','-'),('velocity_step025.json','--')]:
  d=json.loads((out/filename).read_text())[name]
  ax.plot(d['velocity_time'],d['velocity_spread'],style,color=color,lw=2,label=label if style=='-' else None)
 ax.annotate(f"{json.loads((out/'velocity_step1.json').read_text())[name]['velocity_spread'][-1]:.3f}",(15.5,json.loads((out/'velocity_step1.json').read_text())[name]['velocity_spread'][-1]),xytext=(7,0),textcoords='offset points',color=color,va='center')
ax.axhline(0,color='#777777',lw=.8)
ax.set(xlim=(0,17.3),ylim=(-.02,1.07),xlabel='Integration time (interval midpoint)',ylabel='Mean velocity standard deviation\nrelative to the first interval',title='Velocities remain dispersed in the inspected model')
ax.legend(frameon=False,loc='upper right')
ax.text(.35,.38,'Solid: grid step 1   ·   Dashed: grid step 0.25\nCora · seed 0 · trained T = 16, K = 1 · all channels',transform=ax.transAxes,fontsize=9,color='#555555')
fig.savefig(out/'velocity_dispersion.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.3),layout='constrained')
ax.set(xlim=(-.7,6.7),ylim=(-1.35,1.35)); ax.axis('off')
for x,name,phase,color in [(0,'A','0','#e5eeeb'),(3,'B','π/2','#b9d8d0'),(6,'C','2π/3','#e5eeeb')]:
 ax.add_patch(Circle((x,.4),.34,facecolor=color,edgecolor='#247568',lw=1.7))
 ax.text(x,.4,name,ha='center',va='center',weight='bold',fontsize=15)
 ax.text(x,1.04,f'Phase = {phase}',ha='center',fontsize=11)
for x1,x2 in [(.4,2.6),(5.6,3.4)]: ax.add_patch(FancyArrowPatch((x1,.4),(x2,.4),arrowstyle='-|>',mutation_scale=16,color='#247568',lw=1.7))
ax.text(1.5,.67,'weight ½',ha='center',fontsize=10);ax.text(4.5,.67,'weight ½',ha='center',fontsize=10)
ax.text(1.5,.05,'½ sin(−π/2) = −½',ha='center');ax.text(4.5,.05,'½ sin(π/6) = +¼',ha='center')
ax.text(3,-.57,'Net sine interaction at B: −¼',ha='center',weight='bold',fontsize=12)
ax.text(3,-1.0,'B keeps its own drive:  d xᴮ/dt = π/2 − ¼ ≈ 1.321',ha='center',fontsize=11)
fig.savefig(out/'three_node_example.png',dpi=200);plt.close(fig)
rows=[]
for dataset in ['cora','citeseer','pubmed']:
 vals={}
 for model in ['kuramoto','diffusion_source']:
  runs=json.loads((base/f'sherlock_R/results/controls/{dataset}_{model}.json').read_text())
  shutil.copyfile(base/f'sherlock_R/results/controls/{dataset}_{model}.json',out/f'{dataset}_{model}.json')
  acc=[100*r['test'] for r in runs if r['value']==8]
  assert len(acc)==3
  vals[model]={'mean':statistics.mean(acc),'sample_std':statistics.stdev(acc),'seeds':3}
 vals['dataset']=dataset;vals['time']=8;vals['difference']=vals['diffusion_source']['mean']-vals['kuramoto']['mean'];rows.append(vals)
(out/'forcing_summary.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
