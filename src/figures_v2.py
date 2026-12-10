"""Figures of the revised article (v2.0) from results/v2/*.json.

    python -m src.figures_v2 [results/v2/sarah3]   -> figures/v2/Figure_1..5.(png|pdf), Graphical_abstract.tif

Each ``figN`` function returns a matplotlib Figure and does not save it, so
the same drawing code serves this command and an interactive session.

Style (plain matplotlib, set by ``use_style``): one sans-serif typeface, a
three-step size ladder (9/8/7 pt at the printed width of 190 mm), open frame,
outward ticks, frameless legends, left-aligned regular-weight panel titles,
bold single-letter panel labels. Site colours are fixed across figures and
every series also differs by marker shape, so the figures survive greyscale
print and colour-vision deficiency.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures' / 'v2'

INK = '#191919'
INK2 = '#555555'
GRID = '#e7e7e7'
AXIS = '#9a9a9a'
ORDER = ['southampton', 'birmingham', 'liverpool', 'eskdalemuir', 'edinburgh', 'lerwick']
NAME = {'southampton': 'Southampton', 'birmingham': 'Birmingham', 'liverpool': 'Liverpool',
        'eskdalemuir': 'Eskdalemuir', 'edinburgh': 'Edinburgh', 'lerwick': 'Lerwick', 'camborne': 'Camborne'}
COL = {'eskdalemuir': '#257de0', 'edinburgh': '#f47230', 'birmingham': '#00b894',
       'southampton': '#f2a600', 'liverpool': '#ee7fac', 'lerwick': '#008a17', 'camborne': '#6a4ce2'}
MRK = {'southampton': 'o', 'birmingham': 's', 'liverpool': '^', 'eskdalemuir': 'D', 'edinburgh': 'v',
       'lerwick': 'P', 'camborne': 'X'}
C_TMY, C_MULTI = '#f47230', '#257de0'       # typical-year design / multi-year design
WIDTH_IN = 190 / 25.4                       # double-column width of the journal

STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.6, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
    'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'lines.linewidth': 1.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
}
LOOK = {   # study-specific look, applied on top of either style
    'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'grid.linestyle': '-', 'axes.axisbelow': True,
    'lines.linewidth': 1.3, 'lines.markersize': 4.6, 'lines.markeredgecolor': 'white', 'lines.markeredgewidth': 0.7,
    'axes.titlepad': 7,
}


def use_style():
    plt.rcParams.update(STYLE)
    plt.rcParams.update(LOOK)


def load(resdir=None):
    resdir = Path(resdir or (ROOT / 'results' / 'v2' / 'sarah3'))
    d = {'site': {k: json.loads((resdir / f'site_{k}.json').read_text()) for k in ORDER},
         'econ': {k: json.loads((resdir / f'econ_{k}.json').read_text()) for k in ORDER},
         'common': json.loads((resdir / 'econ_common.json').read_text()),
         'val': json.loads((resdir.parent / 'validation_bsrn.json').read_text()),
         'fd': json.loads((resdir.parent / 'figdata.json').read_text())}
    return d


def _panel(ax, letter, dx=-0.16, dy=1.05):
    """Bold single-letter panel label outside the top-left corner."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold',
            fontsize=plt.rcParams['font.size'] + 1, va='bottom', ha='left', color=INK)


def _site_legend(ax, keys=ORDER, **kw):
    h = [Line2D([0], [0], color=COL[k], marker=MRK[k], lw=1.3, label=NAME[k]) for k in keys]
    return ax.legend(handles=h, handlelength=1.8, borderaxespad=0.2, labelspacing=0.3, **kw)


# ---------------------------------------------------------------------------
def fig1(d):
    """Test against measured irradiance (BSRN): (a) quantiles of ten-day
    winter irradiation in the array plane, satellite against measured;
    (b) annual loss of load of the class A design, measured against
    satellite input, one point per well-measured year."""
    val, fd = d['val'], d['fd']
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.25))
    q = fd['tenday_winter_poa_quantiles']
    lo, hi = 1.0, 45.0
    a.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
    a.text(1.42, 1.13, '1:1', color=INK2, fontsize=8, ha='left', va='center')
    for k in ('camborne', 'lerwick'):
        x, y = np.array(q[k]['measured']), np.array(q[k]['satellite'])
        a.plot(x, y, color=COL[k], marker=MRK[k], label=NAME[k])
    k = 'camborne'
    for qq, lab in ((5, '5th percentile'), (50, 'median')):
        i = q[k]['q'].index(qq)
        x, y = q[k]['measured'][i], q[k]['satellite'][i]
        a.annotate(lab, (x, y), xytext=(x * 1.45, y * 0.72), fontsize=8, color=INK2,
                   arrowprops=dict(arrowstyle='-', color=AXIS, lw=0.6, shrinkA=1, shrinkB=3))
    a.set_xscale('log'); a.set_yscale('log')
    a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    ticks = [1, 2, 5, 10, 20, 40]
    a.set_xticks(ticks); a.set_xticklabels([str(t) for t in ticks])
    a.set_yticks(ticks); a.set_yticklabels([str(t) for t in ticks])
    a.minorticks_off()
    a.set_xlabel('Measured ten-day irradiation, array plane (kWh m$^{-2}$)')
    a.set_ylabel('Satellite-derived (kWh m$^{-2}$)')
    a.set_title('Satellite data overstate the dullest winter periods')
    a.legend(loc='upper left', handlelength=1.8, borderaxespad=0.3)
    _panel(a, 'a')

    top = 2.1
    b.plot([0, top], [0, top], color=INK2, lw=0.8)
    b.text(1.60, 1.70, '1:1', color=INK2, fontsize=8, rotation=40, ha='center', va='center')
    b.axhline(1.0, color=INK, lw=0.8)
    b.text(top, 1.03, 'class limit, 1%', ha='right', va='bottom', fontsize=8, color=INK)
    for k in ('camborne', 'lerwick'):
        r = val[k]['end_to_end']['design_rule_test']['A']
        yrs = sorted(r['measured_input_lolp_by_year'])
        xs = [max(r['satellite_input_study_chain_lolp_by_year'][y], r['satellite_input_pvgis_chain_lolp_by_year'][y]) for y in yrs]
        ys = [r['measured_input_lolp_by_year'][y] for y in yrs]
        b.plot(xs, ys, ls='none', color=COL[k], marker=MRK[k], ms=5.6,
               label=f"{NAME[k]}, {len(yrs)} years")
        j = int(np.argmax(ys))
        if ys[j] > 1.0:
            b.annotate(str(yrs[j]), (xs[j], ys[j]), xytext=(xs[j] + 0.12, ys[j]), fontsize=8, color=INK2, va='center')
    b.set_xlim(-0.06, top); b.set_ylim(-0.06, top)
    b.set_xlabel('Annual loss of load, satellite input (% of hours)')
    b.set_ylabel('Measured input (% of hours)')
    b.set_title('Class A designs under measured irradiance')
    b.legend(loc='lower right', handlelength=1.2, borderaxespad=0.6)
    _panel(b, 'b')
    fig.tight_layout(w_pad=2.4)
    return fig


def fig2(d):
    """Year-by-year reliability, 2005-2023 (n = 19 years per group): the
    design sized on the typical year against the class A multi-year design.
    (a) annual loss of load; (b) longest outage in the year."""
    site = d['site']
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.35))
    series = (('tmy', 'Sized on the typical year', C_TMY, '^'),
              ('A', 'Sized on 19 years, class A', C_MULTI, 'o'))
    rng = np.random.default_rng(4)
    miss = []
    for ax, field in ((a, 'lolp_by_year'), (b, 'longest_by_year')):
        for i, k in enumerate(ORDER):
            for j, (kind, lab, col, mk) in enumerate(series):
                dd = site[k]['tmy_designs']['1.0'] if kind == 'tmy' else site[k]['classes']['A']
                ch = dd['binding_chain']
                v = np.array(list(dd[ch][field].values()), dtype=float)
                x0 = i + (-0.19 if j == 0 else 0.19)
                x = x0 + rng.uniform(-0.085, 0.085, len(v))
                ax.plot(x, v, ls='none', marker=mk, color=col, ms=4.0, alpha=0.85, label=lab if i == 0 else None)
                ax.plot([x0 - 0.15, x0 + 0.15], [np.median(v)] * 2, color=INK, lw=1.6, solid_capstyle='butt', zorder=3)
                if field == 'lolp_by_year' and kind == 'tmy':
                    miss.append(int((v > 1.0).sum()))
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([NAME[k] for k in ORDER], rotation=30, ha='right')
        ax.grid(axis='x', visible=False)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
    a.axhline(1.0, color=INK, lw=0.8)
    a.text(len(ORDER) - 0.42, 1.13, 'target, 1%', ha='right', va='bottom', fontsize=8, color=INK)
    a.set_ylabel('Annual loss of load (% of hours)')
    b.set_ylabel('Longest outage in the year (h)')
    a.set_ylim(bottom=-0.15); b.set_ylim(bottom=-5)
    a.set_title(f'Typical-year designs exceed 1% in {min(miss)}–{max(miss)} of 19 years')
    b.set_title('Their outages last days, not hours')
    h, lab = a.get_legend_handles_labels()
    h.append(Line2D([0], [0], color=INK, lw=1.6)); lab.append('Median of the 19 years')
    a.legend(h, lab, loc='upper left', handlelength=1.2, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.3)
    _panel(a, 'a'); _panel(b, 'b')
    fig.tight_layout(w_pad=2.4)
    return fig


def fig3(d):
    """Price of reliability: (a) lifetime cost by design basis; (b) share of
    years in which annual loss of load exceeds 1% (seasonal block bootstrap,
    3,000 synthetic years, ten-day blocks, the less favourable PV chain)."""
    site = d['site']
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.3))
    cats = ['Typical\nyear', 'Class A', 'Class B', 'Class C', 'Class D']
    for k in ORDER:
        S = site[k]
        dd = [S['tmy_designs']['1.0']] + [S['classes'][c] for c in 'ABCD']
        a.plot(range(5), [x['npc_5pct'] / 1000.0 for x in dd], color=COL[k], marker=MRK[k])
        bo = S['bootstrap']
        p = [max(bo[f'tmy1.0_{ch}_b10']['p_exceed_1'] for ch in ('study', 'pvgis'))]
        p += [max(bo[f'class{c}_{ch}_b10']['p_exceed_1'] for ch in ('study', 'pvgis')) for c in 'ABCD']
        b.plot(range(5), np.array(p) * 100.0, color=COL[k], marker=MRK[k])
    for ax in (a, b):
        ax.set_xticks(range(5)); ax.set_xticklabels(cats)
        ax.set_xlim(-0.35, 4.35)
        ax.grid(axis='x', visible=False)
    a.set_ylabel('Net present cost over 25 years (£ thousand)')
    a.set_ylim(bottom=10)
    a.set_title('Each step in reliability adds cost')
    b.set_ylabel('Years above 1% loss of load (% of years)')
    b.set_ylim(-2, None)
    b.set_title('Chance that a year exceeds the 1% target')
    _site_legend(b, loc='upper right')
    _panel(a, 'a'); _panel(b, 'b')
    fig.tight_layout(w_pad=2.4)
    return fig


def fig4(d):
    """Battery temperature: (a) hours per year at or below a temperature for
    the class D design at Eskdalemuir, by enclosure; (b) lifetime cost of the
    re-sized class A and class D designs by enclosure at the three coldest
    sites, enclosure cost included."""
    site, fd = d['site'], d['fd']
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.45), gridspec_kw={'width_ratios': [1.0, 1.12]})
    c = fd['battery_temperature_hours_at_or_below']['eskdalemuir']
    T = np.array(c['temps_c'])
    lines = (('battery_at_air_temperature', 'Air temperature', '#257de0', 'o'),
             ('uninsulated_cabinet', 'Uninsulated cabinet', '#f47230', 's'),
             ('insulated_cabinet', 'Insulated cabinet', '#00b894', '^'),
             ('buried', 'Buried at 0.75 m', '#f2a600', 'D'))
    for key, lab, col, mk in lines:
        y = np.array(c[key], dtype=float)
        y[y <= 0] = np.nan
        ok = np.where(np.isfinite(y))[0]
        a.plot(T, y, color=col, marker=mk, markevery=(int(ok[0]) + 2, 8) if len(ok) else None, ms=4.2, label=lab)
    # floor of the log axis: one hour in the 19-year record is 0.05 h a year
    a.set_yscale('log'); a.set_ylim(0.04, 9000); a.set_xlim(-25, 20)
    a.set_xticks([-20, -10, 0, 10, 20])
    a.set_yticks([0.1, 1, 10, 100, 1000, 8760]); a.set_yticklabels(['0.1', '1', '10', '100', '1k', '8.76k'])
    a.minorticks_off()
    for x in (0, 5):
        a.axvline(x, color=INK, lw=0.8)
    a.text(0.4, 0.048, '0 °C\nlimit', ha='left', va='bottom', fontsize=8, color=INK, linespacing=1.05)
    a.text(5.4, 0.048, '5 °C\n(stricter)', ha='left', va='bottom', fontsize=8, color=INK, linespacing=1.05)
    a.set_xlabel('Battery temperature at Eskdalemuir (°C)')
    a.set_ylabel('Hours per year at or below the temperature')
    a.set_title('The enclosure sets how cold the battery gets')
    a.legend(loc='upper left', handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    _panel(a, 'a')

    rows = (('battery_at_air_temperature', 'Battery at\nair temperature'),
            ('uninsulated_cabinet', 'Uninsulated\ncabinet'),
            ('insulated_cabinet', 'Insulated cabinet\n(central case)'),
            ('insulated_self_heating', 'Insulated cabinet,\nself-heating battery'),
            ('buried', 'Buried at 0.75 m'))
    sites = ['birmingham', 'eskdalemuir', 'edinburgh']
    off = {'birmingham': 0.22, 'eskdalemuir': 0.0, 'edinburgh': -0.22}
    for r, (key, lab) in enumerate(rows):
        yb = len(rows) - 1 - r
        for k in sites:
            e = site[k]['enclosures'][key]
            for cn, mk, fill in (('A', 'o', True), ('D', 's', False)):
                dd = e.get(cn)
                if not dd:
                    continue
                b.plot([dd['npc_5pct'] / 1000.0], [yb + off[k]], ls='none', marker=mk, ms=5.2, color=COL[k],
                       markerfacecolor=COL[k] if fill else 'white', markeredgecolor='white' if fill else COL[k],
                       markeredgewidth=0.7 if fill else 1.2)
    b.set_yticks(range(len(rows))); b.set_yticklabels([lab for _, lab in rows][::-1])
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.grid(axis='y', visible=False)
    for yb in range(len(rows) - 1):
        b.axhline(yb + 0.5, color=GRID, lw=0.5)
    b.set_xlabel('Net present cost, enclosure included (£ thousand)')
    b.set_title('Lifetime cost after re-sizing')
    h = [Line2D([0], [0], ls='none', marker='o', color=COL[k], label=NAME[k]) for k in sites]
    h += [Line2D([0], [0], ls='none', marker='o', color=INK2, label='Class A'),
          Line2D([0], [0], ls='none', marker='s', color=INK2, markerfacecolor='white', markeredgecolor=INK2,
                 markeredgewidth=1.2, label='Class D')]
    b.legend(handles=h, loc='lower right', ncol=1, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
    _panel(b, 'b', dx=-0.40)
    fig.tight_layout(w_pad=2.0)
    return fig


def fig5(d):
    """(a) Lifetime cost of supplies with no unmet hour in the record, sites
    ordered by December yield; (b) class A lifetime cost against load."""
    site, econ, common = d['site'], d['econ'], d['common']
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.45), gridspec_kw={'width_ratios': [1.32, 1.0]})
    order = sorted(ORDER, key=lambda k: -site[k]['resource']['pvgis']['dec_daily_kwh_per_kwp'])
    diesel = common['diesel_A2']['0.05']['wear_based_2']['npc']
    opts = (('PV–LFP, class D', lambda k: econ[k]['pv_lfp']['D']['0.05']['npc'], '#257de0', 'o'),
            ('PV–lead-acid, class D', lambda k: econ[k]['pv_agm']['D']['npc_5pct'] if econ[k]['pv_agm']['D'] else np.nan, '#f47230', 's'),
            ('PV–LFP with fuel cell', lambda k: econ[k]['pv_lfp_dmfc']['npc'], '#00b894', '^'),
            ('PV–LFP with diesel set', lambda k: econ[k]['pv_lfp_genset']['npc'], '#f2a600', 'D'),
            ('Diesel set, 2 visits a year', lambda k: diesel, '#ee7fac', 'v'))
    ends = []
    for lab, f, col, mk in opts:
        y = np.array([f(k) for k in order], dtype=float) / 1000.0
        a.plot(range(len(order)), y, color=col, marker=mk, label=lab)
        ends.append((y[-1], lab))
    ends.sort()
    ypos = []
    span = max(e[0] for e in ends) - 10.0
    for y, lab in ends:                       # direct labels at the right end, nudged apart
        yy = y if not ypos else max(y, ypos[-1] + 0.075 * span)
        ypos.append(yy)
        a.text(len(order) - 1 + 0.13, yy, lab, fontsize=8, va='center', ha='left', color=INK)
    a.set_xticks(range(len(order))); a.set_xticklabels([NAME[k] for k in order], rotation=30, ha='right')
    a.set_xlim(-0.3, len(order) - 1 + 2.15)
    a.grid(axis='x', visible=False)
    a.set_ylabel('Net present cost over 25 years (£ thousand)')
    a.set_ylim(bottom=10)
    a.set_title('Supplies with no unmet hour in the record')
    _panel(a, 'a')

    for k in ORDER:
        L = econ[k]['load_classes']
        xs = [v['load_w'] for v in L.values()]
        ys = [v['A']['npc_5pct'] / 1000.0 if v.get('A') else np.nan for v in L.values()]
        o = np.argsort(xs)
        b.plot(np.array(xs)[o], np.array(ys)[o], color=COL[k], marker=MRK[k])
    b.set_xscale('log'); b.set_xticks([2, 5, 14.64, 30]); b.set_xticklabels(['2', '5', '15', '30']); b.minorticks_off()
    b.set_xlabel('Continuous load (W)')
    b.set_ylabel('Net present cost, class A (£ thousand)')
    b.set_ylim(bottom=0)
    b.set_title('Cost against load')
    _site_legend(b, loc='upper left')
    _panel(b, 'b')
    fig.tight_layout(w_pad=1.6)
    return fig


GA_SIZE_IN = (13.28, 5.31)     # graphical abstract: 1328 x 531 px at 100 dpi, saved at 300 dpi
GA_SIZES = (20, 19, 18)        # titles and axis labels / row labels / tick labels, in points on that canvas


def _rows(ax, labels, lo, hi, ends, colors, xmax, dots=None):
    """Rows of a horizontal range chart: a text label above each bar, a value label at its end."""
    fa = plt.rcParams['legend.fontsize']
    for i, (lab, l, h, e, col) in enumerate(zip(labels, lo, hi, ends, colors)):
        has_dots = dots is not None and dots[i] is not None
        ax.barh(i + 0.20, h - l, left=l, height=0.30, color=col, alpha=0.35 if has_dots else 1.0, lw=0, zorder=2)
        if has_dots:
            ax.plot(dots[i], [i + 0.20] * len(dots[i]), ls='none', marker='o', ms=9, color=col,
                    markeredgecolor='white', markeredgewidth=1.2, zorder=3)
        ax.text(0, i - 0.22, lab, ha='left', va='center', fontsize=fa, color=INK)
        ax.text(h + (0.035 if has_dots else 0.015) * xmax, i + 0.20, e, ha='left', va='center', fontsize=fa, color=INK)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_yticks([])
    ax.set_xlim(0, xmax)
    ax.grid(axis='y', visible=False)
    ax.spines['left'].set_visible(False)


def save_tiff_rgb(fig, path, dpi=300):
    """Save ``fig`` as an LZW-compressed RGB TIFF on a white background (journal artwork format)."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi)
    buf.seek(0)
    im = Image.open(buf).convert('RGBA')
    bg = Image.new('RGB', im.size, 'white')
    bg.paste(im, mask=im.split()[3])
    bg.save(path, dpi=(dpi, dpi), compression='tiff_lzw')


def graphical_abstract(d):
    """Graphical abstract: (left) years in which the typical-year design misses the 1% loss-of-load target;
    (centre) cost of the four multi-year reliability classes over the typical-year design, range over the six
    sites; (right) 25-year net present cost of the diesel benchmark at 12 and at 2 visits a year against the
    PV-LFP class A design at two visits a year."""
    site, common = d['site'], d['common']
    fa = plt.rcParams['legend.fontsize']
    fig, (a, b, c) = plt.subplots(1, 3, figsize=GA_SIZE_IN, gridspec_kw={'width_ratios': [1.0, 1.1, 1.1]})
    # left: typical-year designs in the nineteen real years
    miss = []
    for k in ORDER:
        t = site[k]['tmy_designs']['1.0']
        v = np.array(list(t[t['binding_chain']]['lolp_by_year'].values()), dtype=float)
        miss.append(int((v > 1.0).sum()))
    n_years = len(v)
    y = np.arange(len(ORDER))
    a.barh(y, miss, height=0.62, color=C_TMY, zorder=2)
    for yi, m in zip(y, miss):
        a.text(m + 0.35, yi, str(m), va='center', ha='left', fontsize=fa, color=INK)
    a.set_yticks(y)
    a.set_yticklabels([NAME[k] for k in ORDER])
    a.set_ylim(len(ORDER) - 0.5, -0.5)
    a.set_xlim(0, n_years)
    a.set_xticks([0, 5, 10, 15, n_years])
    a.grid(axis='y', visible=False)
    a.tick_params(axis='y', length=0)
    a.set_xlabel(f'Years above 1% target, of {n_years}')
    a.set_title('Typical-year sizing fails')
    # centre: price of the reliability classes
    over = {cn: [100.0 * (site[k]['classes'][cn]['npc_5pct'] / site[k]['tmy_designs']['1.0']['npc_5pct'] - 1.0)
                 for k in ORDER] for cn in 'ABCD'}
    labels = ['A: 1% missed in one year', 'B: 1% met every year', 'C: 0.1% met every year', 'D: no outage in the record']
    lo = [min(over[cn]) for cn in 'ABCD']
    hi = [max(over[cn]) for cn in 'ABCD']
    _rows(b, labels, lo, hi, [f'+{l:.0f}–{h:.0f}%' for l, h in zip(lo, hi)], [C_MULTI] * 4, 68.0)
    b.set_xticks([0, 20, 40, 60])
    b.set_xlabel('Added lifetime cost (%)')
    b.set_title('Multi-year sizing: its price')
    # right: diesel benchmark against PV-LFP class A
    dz = common['diesel_A2']['0.05']
    pv = sorted(site[k]['classes']['A']['npc_5pct'] / 1000.0 for k in ORDER)
    d12, d2 = dz['standby_code_12']['npc'] / 1000.0, dz['wear_based_2']['npc'] / 1000.0
    _rows(c, ['Diesel, 12 visits a year', 'Diesel, 2 visits a year', 'Solar–battery, 2 visits'],
          [0, 0, pv[0]], [d12, d2, pv[-1]], [f'£{d12:.0f}k', f'£{d2:.0f}k', f'£{pv[0]:.0f}–{pv[-1]:.0f}k'],
          [INK2, INK2, C_MULTI], 52.0, dots=[None, None, pv])
    c.set_xticks([0, 10, 20, 30, 40, 50])
    c.set_xlabel('25-year cost (£ thousand)')
    c.set_title('Against diesel, visits decide')
    fig.subplots_adjust(left=0.122, right=0.975, top=0.875, bottom=0.185, wspace=0.2)
    return fig


FIGS = {'Figure_1': fig1, 'Figure_2': fig2, 'Figure_3': fig3, 'Figure_4': fig4, 'Figure_5': fig5}


def main(resdir=None, outdir=None):
    use_style()
    d = load(resdir)
    out = Path(outdir or OUT)
    out.mkdir(parents=True, exist_ok=True)
    for name, f in FIGS.items():
        fig = f(d)
        fig.savefig(out / f'{name}.png')
        fig.savefig(out / f'{name}.pdf')
        plt.close(fig)
    with plt.rc_context({'font.size': GA_SIZES[0], 'axes.labelsize': GA_SIZES[0], 'axes.titlesize': GA_SIZES[0],
                         'legend.fontsize': GA_SIZES[1], 'xtick.labelsize': GA_SIZES[2], 'ytick.labelsize': GA_SIZES[2],
                         'savefig.bbox': 'standard', 'axes.titlepad': 12}):
        fig = graphical_abstract(d)
        save_tiff_rgb(fig, out / 'Graphical_abstract.tif')
        plt.close(fig)
    print('figures written to', out)


if __name__ == '__main__':
    matplotlib.use('Agg')
    main(sys.argv[1] if len(sys.argv) > 1 else None)
