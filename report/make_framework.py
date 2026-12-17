import sys; sys.path.insert(0, sys.argv[1]) if len(sys.argv) > 2 else None  # usage: python make_framework.py [extra sys.path] framework.png
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(11, 3.9), dpi=250); ax.set_xlim(0, 112); ax.set_ylim(0, 44); ax.axis('off')
ink = '#1f2937'; muted = '#6b7280'; cin = '#e8eef7'; cbm = '#fdf0e3'; cde = '#ede9fe'; crr = '#e7f3ea'; clg = '#d5ecd9'
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.0', fc=fc, ec=ink, lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=7.4, weight='bold', color=ink)
    ax.text(x + w / 2, y + h - 6.0, body, ha='center', va='top', fontsize=5.9, color=ink, linespacing=1.3)
def arrow(a, b, label=None, dy=1.1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, lw=0.8, color=ink))
    if label: ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, label, ha='center', fontsize=5.6, color=muted)
box(0.5, 25, 12, 16, 'Five reviews', 'r1 ... r5 of one\nunknown product', cin)
box(0.5, 3, 12, 16, 'Catalog', '50,000 products\ntitle, store,\nfeatures, description', cin)
box(17, 25, 15, 16, 'BM25 v2', 'title x3 + store +\nfeatures + descr.\nk1=12, b=1.0\ndistinct terms', cbm)
box(17, 3, 15, 16, 'Dense bi-encoder', 'DistilBERT\nInfoNCE, in-batch\n+ BM25 hard neg.', cde)
box(37, 14, 13, 16, 'RRF fusion', 'BM25 top-100\n+ dense top-100\nkeep top 100', cin)
box(55, 14, 15, 16, 'Stage 2: rerank', 'ELECTRA-base\ncross-encoder\nlistwise CE\nce + z(RRF) + .25 z(cos)', crr)
box(75, 14, 15, 16, 'Stage 3: cascade', 'ELECTRA-large\ncross-encoder\non stage-2 top 30\nz(s2) + 3 z(large)', clg)
box(95, 14, 16.5, 16, 'Top-10 IDs', 'one-to-one prior:\ndemote a product\nclaimed more strongly\nby another query', cin)
arrow((12.9, 33), (17, 33), 'query'); arrow((12.9, 11), (17, 11), 'encode')
arrow((12.9, 16), (17, 30)); arrow((12.9, 30), (17, 15))
arrow((32.4, 33), (37, 25)); arrow((32.4, 11), (37, 19))
arrow((50.4, 22), (55, 22), '100'); arrow((70.4, 22), (75, 22), '30'); arrow((90.4, 22), (95, 22), 'scores')
plt.savefig(sys.argv[-1], bbox_inches='tight', facecolor='white')
