"""Render blog tables as readable PNGs for Medium, which does not support tables."""
import argparse,re,textwrap
from pathlib import Path
from bs4 import BeautifulSoup
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('html',type=Path);p.add_argument('output',type=Path);args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
soup=BeautifulSoup(args.html.read_text(),'html.parser')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
for n,t in enumerate(soup.select('table'),1):
 for node in t.select('sub'):node.replace_with(node.get_text().translate(str.maketrans({'i':'ᵢ','j':'ⱼ','h':'ₕ'})))
 for node in t.select('sup'):node.replace_with(node.get_text().translate(str.maketrans('0123456789−-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁻')))
 rows=[[re.sub(r' +([ᵢⱼₕ⁰¹²³⁴⁵⁶⁷⁸⁹⁻),;.])',r'\1',c.get_text(' ',strip=True)) for c in r.select('th,td')] for r in t.select('tr')]
 cols=len(rows[0]); widths={1:[.32,.30,.38],2:[.15,.39,.46],3:[.42,.29,.29],4:[.16,.25,.32,.12,.15]}[n]
 wrap=[max(9,int(w*94)) for w in widths]
 rows=[['\n'.join(textwrap.wrap(c,width=wrap[j],break_long_words=False)) for j,c in enumerate(r)] for r in rows]
 lines=[max(c.count('\n')+1 for c in r) for r in rows]
 height=sum(.27*x+.2 for x in lines)
 fig,ax=plt.subplots(figsize=(9.6,height));ax.axis('off')
 tab=ax.table(cellText=rows,cellLoc='left',colWidths=widths,bbox=[0,0,1,1]);tab.auto_set_font_size(False);tab.set_fontsize(11.5)
 for (r,c),cell in tab.get_celld().items():
  cell.set_height((.27*lines[r]+.2)/height);cell.set_edgecolor('#d4dcd8');cell.set_linewidth(.6);cell.PAD=.07
  if r==0:cell.set_facecolor('#e0ede8');cell.set_text_props(weight='bold',color='#173a31')
  else:cell.set_facecolor('#ffffff' if r%2 else '#f5f8f7')
 fig.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005)
 fig.savefig(args.output/f'table{n}.png',dpi=180,facecolor='white');plt.close(fig)
 print('Rendered',n,cols,'columns')
