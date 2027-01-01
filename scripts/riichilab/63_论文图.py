"""论文的图，中英文各一套，数字全部从 论文/数据 里读。期刊样式：西文 Times New Roman、刻度朝内、不画网格、颜色克制，线型和标记一起区分。用法：python 63_论文图.py <论文文件夹>"""
import csv, json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
R = sys.argv[1]; D = R + '/数据/'; J = lambda f: json.load(open(D + f, encoding='utf8')); BL, OR, RD, TL, GR, PU, INK, GY = '#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F', '#B07AA1', '#222222', '#8a8a8a'
plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun', 'Malgun Gothic', 'Meiryo'], 'mathtext.fontset': 'stix', 'font.size': 10, 'axes.linewidth': .8, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'axes.unicode_minus': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
PAIR, CNT = np.full((214, 214), np.nan), J('pairwise_summary.json')['accounts']
for r in csv.DictReader(open(D + 'pairwise.csv', encoding='utf-8-sig')): i, j, p = int(r['rank_a']) - 1, int(r['rank_b']) - 1, float(r['confidence_a_stronger_percent']); PAIR[i, j], PAIR[j, i] = p, 100 - p
rep, sim, top, lead, board = J('repeatability.json'), J('simulation.json'), J('ranking.json')['top'], list(csv.DictReader(open(D + 'daily_leaders.csv', encoding='utf-8-sig'))), J('daily_351.json')


def draw(zh):
    T = lambda a, b: a if zh else b; out = R + ('/图_中文/' if zh else '/图_英文/'); P, O = T('平台公式', "Arena's formula"), T('本文方法', 'Our method'); save = lambda f, n: (f.savefig(out + n + '.png'), plt.close(f)); tag = lambda a, t: a.set_title(t, loc='left', fontsize=10.5, pad=7)
    # ---- 图 1 流程
    f, a = plt.subplots(figsize=(9.2, 2.9)); a.set_xlim(-.6, 101); a.set_ylim(0, 31); a.axis('off')
    def box(x, y, w, h, t, c): a.add_patch(plt.Rectangle((x, y), w, h, fc=c + '22', ec=c, lw=1.1)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=9.3, linespacing=1.35)
    def arr(x0, y0, x1, y1): a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1, shrinkA=0, shrinkB=0))
    box(0, 11, 15, 9, T('平台提供的\n完整牌谱', 'Complete records\nfrom the arena'), GY); box(22, 19, 26, 10, T('每个半庄的牌运：\n对实际结果的估计，减去\n所有可能结果的平均', 'Luck of every hanchan:\nestimate for the actual outcome\nminus average over all outcomes'), BL); box(22, 2, 26, 10, T('逐日统计打法，\n从变化中推断\n更换权重的日期', 'Play counted day by day:\ndates of weight replacement\ninferred from changes'), GR); box(55, 10, 22, 11, T('在平台的评分模型里\n扣除牌运，区分版本，\n并估计座位的影响', "Arena's rating model:\nluck removed, versions\nseparated, seats estimated"), OR); box(83.5, 10, 16.5, 11, T('各账号的评分、\n名次范围，以及\n两两比较的把握', 'Ratings, ranges\nof ranks, pairwise\ncomparisons'), RD)
    arr(15, 17, 22, 23); arr(15, 14, 22, 7.5); arr(48, 24, 55, 18); arr(48, 7, 55, 13); arr(77, 15.5, 83.5, 15.5); save(f, 'fig1_pipeline')
    # ---- 图 2 重复性
    f, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=.34)); g = np.linspace(-90, 90, 721); kde = lambda x, h=4.0: np.exp(-.5 * ((g[:, None] - x) / h) ** 2).sum(1) / (len(x) * h * (2 * np.pi) ** .5) * 500
    for k, c, al, lw, z in (('platform', OR, .30, 1.8, 2), ('full', BL, .22, 2.0, 3)): y = kde(np.array(rep['halves'][k]['diffs'])); a.fill_between(g, y, color=c, alpha=al, lw=0, zorder=z); a.plot(g, y, color=c, lw=lw, zorder=z + 2, solid_joinstyle='round')
    a.text(13, 12.3, O, color=BL, fontsize=10.5, ha='left'); a.text(T(31, 23.5), T(4.4, 5.35), P, color='#C46A12', fontsize=10.5, ha='left')
    a.set_xlim(-90, 90); a.set_ylim(0, 15.5); a.set_xticks(range(-75, 76, 25)); a.set_yticks(range(0, 16, 5)); a.set_xlabel(T('同一个账号两次结果之差（分）', 'Difference between the two results (points)')); a.set_ylabel(T('平滑后的比例（%，每5分）', 'Smoothed share (%, per 5 points)')); tag(a, T('(a) 随机分成两半', '(a) Two random halves of the hanchan'))
    H, t = rep['halves'], rep['tenth']; rows = [(T('随机分成两半，全部账号对', 'Two halves, all pairs'), *(100 * H[k]['flips'] / rep['halves_total'] for k in ('platform', 'full'))), (T('随机分成两半，双方都打满10000个半庄', 'Two halves, both with at least 10,000 hanchan'), *(100 * H[k]['flips_10k'] / rep['halves_total_10k'] for k in ('platform', 'full'))), (T('一份与九份对照，差距明确的账号对', 'One part against nine, clearly separated pairs'), *(100 * t['methods'][k]['screened'] / t['screened'] for k in ('platform', 'full'))), (T('一份与九份对照，全部账号对', 'One part against nine, all pairs'), *(100 * t['methods'][k]['unscreened'] / t['total'] for k in ('platform', 'full')))]
    for y, (n, p, q) in zip((0, 1, 2.3, 3.3), rows): b.plot([q, p], [y, y], color='#bbbbbb', lw=1.6, zorder=1); b.scatter(p, y, s=46, marker='s', color=OR, zorder=3); b.scatter(q, y, s=50, marker='o', color=BL, zorder=3); b.text(p + .7, y, '%.1f' % p, va='center', fontsize=9); b.text(q - .7, y, '%.1f' % q, va='center', ha='right', fontsize=9); b.text(.5, y - .27, n, fontsize=9.3, va='bottom')
    b.set_ylim(3.8, -.75); b.set_xlim(0, 24); b.set_yticks([]); b.set_xlabel(T('顺序相反的账号对（%）', 'Pairs in opposite order (%)')); b.text(rows[0][2] + .55, .26, O, color=BL, fontsize=10, ha='right', va='center'); b.text(rows[0][1] - .55, .26, P, color='#C46A12', fontsize=10, ha='left', va='center'); tag(b, T('(b) 顺序相反的账号对', '(b) Pairs in opposite order')); save(f, 'fig2_repeatability')
    # ---- 图 3 校准
    f, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.7), gridspec_kw=dict(wspace=.3))
    for k, c, m, l, n in (('全部 官网公式', OR, 's', '-', P), ('全部 正式的量法', BL, 'o', '-', O)): x = np.array(sim[k]['pair']); a.plot(100 * x[:, 1] / x[:, 0], 100 * x[:, 2] / x[:, 0], marker=m, color=c, ls=l, lw=1.3, ms=5, label=n); y = np.array(sim[k]['best']); b.plot(100 * y[:, 1] / y[:, 0], 100 * y[:, 2] / y[:, 0], marker=m, color=c, ls=l, lw=1.3, ms=5, label=n)
    for q, lo, hi in ((a, 50, 101), (b, 0, 70)): q.plot([lo, hi], [lo, hi], color='#bbbbbb', lw=1.1, zorder=0); q.set_xlim(lo, hi); q.set_ylim(lo, hi); q.set_aspect('equal')
    # 可能性较高的两组，写出组里有多少个账号
    for x_count, x_prob, x_hit in sim['全部 正式的量法']['best'][-2:]:
        b.annotate('n = %d' % x_count, (100 * x_prob / x_count, 100 * x_hit / x_count),
                   xytext=(8, -7 if x_prob / x_count < .3 else 1), textcoords='offset points',
                   va='center', ha='left', fontsize=8.4, color=BL)
    a.set_xlabel(T('给出的把握（%）', 'Stated confidence (%)')); a.set_ylabel(T('实际的正确率（%）', 'Actual accuracy (%)')); b.set_xlabel(T('给出的可能性（%）', 'Stated probability (%)')); b.set_ylabel(T('实际是最强者的比例（%）', 'Share in fact the strongest (%)')); a.legend(loc='upper left', fontsize=9); tag(a, T('(a) 两个账号谁更强', '(a) Which of two accounts is stronger')); tag(b, T('(b) 是不是最强的账号', '(b) Whether an account is the strongest')); save(f, 'fig3_calibration')
    # ---- 图 4 排名
    f, a = plt.subplots(figsize=(8.8, 6.1)); N = 20; f.subplots_adjust(left=.23, right=.74)
    for y, r in enumerate(top[:N]):
        a.plot([r['lo'], r['hi']], [y, y], color=BL, lw=1.7, zorder=2); a.scatter(r['strength'], y, s=34, color=BL, zorder=4); a.scatter(r['platform'], y, s=30, marker='D', facecolors='white', edgecolors=RD, lw=1.1, zorder=3)
        for x, v in ((1.07, '%d' % r['platform_rank']), (1.2, '%d–%d' % tuple(r['rank_range'])), (1.37, '%.0f' % r['p_top10'])): a.text(x, y, v, transform=a.get_yaxis_transform(), ha='center', va='center', fontsize=9.3)
    for x, v in ((1.07, T('平台\n名次', 'Arena\nrank')), (1.2, T('名次范围\n（95%）', 'Rank range\n(95%)')), (1.37, T('进入前十的\n可能性（%）', 'Top ten\n(%)'))): a.text(x, -1.25, v, transform=a.get_yaxis_transform(), ha='center', va='center', fontsize=9, color=INK)
    a.set_yticks(range(N), ['%d  %s (#%d)' % (r['rank'], r['name'], r['id']) for r in top[:N]]); a.set_ylim(N - .4, -.6); a.set_xlim(1858, 1912); a.tick_params(axis='y', length=0); a.set_xlabel(T('评分（分）', 'Rating (points)')); a.legend(handles=[plt.Line2D([], [], marker='o', color=BL, lw=1.7, ms=5.5), plt.Line2D([], [], marker='D', color='none', mfc='white', mec=RD, mew=1.1, ms=5.5)], labels=[T('本文的评分和95%误差范围', 'Our rating and its 95% margin of error'), T('平台公布的评分', 'Rating published by the arena')], loc='lower left', bbox_to_anchor=(-.01, 1.005), ncol=2, fontsize=9, columnspacing=1.4); save(f, 'fig4_ranking')
    # ---- 图 5 前 30 名两两比较：每一格写把握，颜色分三档，最深的一档是 95% 以上；取整时一律向 50 靠，免得 94.9 写成 95
    N = 30; f, a = plt.subplots(figsize=(9.6, 8.7)); f.subplots_adjust(left=.25, right=.87, top=.93, bottom=.09); ed = [0, 5, 20, 50, 80, 95, 100]; cs = ['#C2691A', '#F2BE86', '#FCEFE0', '#E4EEF7', '#93BADB', '#2F6690']
    for y in range(N):
        for x in range(N):
            if x == y: a.add_patch(plt.Rectangle((x, y), 1, 1, fc='#D9D9D9', ec='white', lw=.8)); continue
            p = PAIR[y, x]; k = 5 if p >= 95 else 4 if p >= 80 else 3 if p >= 50 else 2 if p > 20 else 1 if p > 5 else 0; a.add_patch(plt.Rectangle((x, y), 1, 1, fc=cs[k], ec='white', lw=.8)); a.text(x + .5, y + .53, '%d' % (np.floor(p) if p >= 50 else np.ceil(p)), ha='center', va='center', fontsize=7.6, color='white' if k in (0, 5) else INK)
        for x, k in ((31.3, 'stronger_than'), (33.6, 'undecided'), (35.9, 'weaker_than')): a.text(x, y + .53, '%d' % CNT[y][k], ha='center', va='center', fontsize=9)
    for x, t in ((31.3, T('强于', 'Stronger\nthan')), (33.6, T('分不出', 'Not\nseparated')), (35.9, T('弱于', 'Weaker\nthan'))): a.text(x, -.35, t, ha='center', va='bottom', fontsize=8.6, linespacing=1.05)
    a.text(33.6, T(-1.45, -1.75), T('与其余213个账号相比', 'Against the other\n213 accounts'), ha='center', va='bottom', fontsize=9); a.set_xlim(0, N); a.set_ylim(N, 0); a.set_yticks(np.arange(N) + .5, ['%d  %s' % (r['rank'], r['name']) for r in top[:N]], fontsize=9.3); a.xaxis.tick_top(); a.set_xticks(np.arange(N) + .5, [str(r['rank']) for r in top[:N]], fontsize=8.8); a.tick_params(length=0, pad=3); [q.set_visible(False) for q in a.spines.values()]; a.set_xlabel(T('这一列的账号（数字为名次）', 'Account in the column (by rank)'), labelpad=7); a.xaxis.set_label_position('top')
    c = f.add_axes([.34, .045, .44, .02]); [c.add_patch(plt.Rectangle((k, 0), 1, 1, fc=cs[k], ec='white', lw=1)) for k in range(6)]; c.set_xlim(0, 6); c.set_ylim(0, 1); c.set_yticks([]); c.set_xticks(range(7), ['%d' % e for e in ed], fontsize=9); c.tick_params(length=0, pad=2, top=False); [q.set_visible(False) for q in c.spines.values()]; c.set_xlabel(T('这一行的账号比这一列的账号更强的把握（%）', 'Confidence that the account in the row is stronger than the one in the column (%)'), fontsize=9.5, labelpad=3); save(f, 'fig5_pairwise')
    # ---- 图 6 每日第一名：登顶超过两天的三个账号上色，其余灰色、名字直接写在柱子上
    f, (a, b) = plt.subplots(2, 1, figsize=(8.8, 5.0), sharex=True, gridspec_kw=dict(hspace=.25, height_ratios=[1.15, 1])); x = np.arange(len(lead)); col = {'553': '#2a9d8f', '894': '#8e5ea2', '657': '#c98a1b'}; who = lambda r: r['官网榜首']; val = lambda r: float(r['当天有几分是运气'])
    for i, r in enumerate(lead): a.bar(i, val(r), width=.74, color=col.get(r['编号'], '#b9b9b9'), lw=0)
    for k in {r['编号'] for r in lead} - set(col): ix = [i for i, r in enumerate(lead) if r['编号'] == k]; h = max(val(lead[i]) for i in ix); near = max(val(lead[i]) for i in range(max(ix[0] - 1, 0), min(ix[-1] + 2, len(lead)))); up = h < near; a.text(np.mean(ix), h + .9, who(lead[ix[0]]), ha='center', va='bottom', fontsize=8.8, rotation=90 if up else 0)
    a.set_ylabel(T('牌运（分）', 'Luck (points)')); a.set_ylim(0, 38); a.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, lw=0) for c in col.values()], labels=[next(who(r) for r in lead if r['编号'] == k) for k in col], ncol=3, loc='upper right', fontsize=9, handlelength=1.3, columnspacing=1.4, handletextpad=.5); tag(a, T('(a) 榜首账号的牌运', '(a) Luck of the account in first place'))
    b.plot(x, [float(r['官网给的第一把握%']) for r in lead], marker='s', ms=4.2, color=OR, ls='-', lw=1.3, label=T('平台公布的排在第一的比例', 'Share of resamplings in first place (arena)')); b.plot(x, [float(r['真是最强的把握%']) for r in lead], marker='o', ms=4.4, color=BL, lw=1.3, label=T('本文估计它确实最强的可能性', 'Probability that it is the strongest (this paper)')); b.set_ylim(0, 72); b.set_ylabel('%'); b.legend(loc='upper left', fontsize=9, ncol=2, columnspacing=1.6); b.set_xticks(x[::3], [r['日期'][5:] for r in lead][::3]); b.set_xlim(-.7, len(lead) - .3); b.set_xlabel(T('榜单日期（2026年）', 'Date of the board (2026)')); tag(b, T('(b) 榜首账号排在第一的比例，和它确实最强的可能性', '(b) How often the leader is first, and how likely it is to be the strongest')); save(f, 'fig6_daily_leaders')
    # ---- 图 7 窗口缩短的一个例子
    f, (a, b) = plt.subplots(2, 1, figsize=(7.6, 4.3), sharex=True, gridspec_kw=dict(hspace=.12, height_ratios=[1.5, 1])); x = np.arange(len(board)); y = np.array([r['rating'] for r in board]); a.fill_between(x, [r['lo'] for r in board], [r['hi'] for r in board], color=BL, alpha=.18, lw=0); a.plot(x, y, color=BL, marker='o', ms=4, lw=1.4)
    for i in (0, 5, 10, 13, 17, 19): a.annotate(T('第%d名', '#%d') % board[i]['rank'], (i, y[i]), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8.8)
    a.set_ylim(1822, 1952); a.set_ylabel(T('平台公布的评分（分）', 'Published rating')); b.bar(x, [r['games'] / 1000 for r in board], width=.66, color=GY); b.set_ylabel(T('30天内的\n半庄数（千个）', 'Hanchan within\n30 days (1,000s)')); ticks = [*x[:-2:3], x[-1]]; b.set_xticks(ticks, [board[i]['date'][5:] for i in ticks]); b.set_xlim(-1.0, len(board)); b.set_xlabel(T('榜单日期（2026年）', 'Date of the board (2026)')); save(f, 'fig7_window')


for z in (True, False): draw(z)
print('画好')
