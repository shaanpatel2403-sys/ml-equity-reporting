"""Equity and fairness reporting in machine learning clinical prediction models.

Reads equity_items.csv (one row per model) and writes equity_results.json.
Run: python equity_analysis.py
Requires Python 3.9 or later, NumPy and SciPy.
"""
import csv, json, math, os
from collections import Counter, OrderedDict
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DIGITAL = {'npj Digital Medicine', 'Lancet Digital Health', 'NEJM AI'}
MULTIDISCIPLINARY = {'Nature', 'Nature Communications'}
GROUPS = ('Digital health', 'General or specialty medical', 'Multidisciplinary science')


def journal_family(j):
    """Pool specialty journals of one publisher family."""
    if j.startswith('JAMA ') and j != 'JAMA Network Open':
        return 'JAMA specialty journals'
    if j.startswith('Lancet ') and j != 'Lancet Digital Health':
        return 'Lancet specialty journals'
    return j
YEARS = (2024, 2025, 2026)


def wilson(k, n, z=1.959963984540054):
    """Wilson score 95% confidence interval for a proportion."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def prop(k, n):
    lo, hi = wilson(k, n)
    return OrderedDict(k=int(k), n=int(n), pct=round(100 * k / n, 1) if n else None, lo=round(100 * lo, 1), hi=round(100 * hi, 1))


def two_group_p(k1, n1, k2, n2):
    """Chi-square test, or Fisher exact test when any expected count is below 5."""
    tab = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    if (stats.contingency.expected_freq(tab) < 5).any():
        return float(stats.fisher_exact(tab)[1]), 'Fisher exact'
    return float(stats.chi2_contingency(tab, correction=False)[1]), 'chi-square'


def exact_rx2(ks, ns):
    """Fisher-Freeman-Halton exact test for an r x 2 table (events and totals per group), by full enumeration."""
    from scipy.special import gammaln

    def lc(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    ks, ns = [int(k) for k in ks], [int(n) for n in ns]
    K, total_n = sum(ks), sum(ns)
    denom = lc(total_n, K)
    observed = sum(lc(n, k) for k, n in zip(ks, ns)) - denom
    acc = [0.0]

    def rec(i, left, logp):
        if i == len(ns) - 1:
            if 0 <= left <= ns[i]:
                lp = logp + lc(ns[i], left) - denom
                if lp <= observed + 1e-9:
                    acc[0] += math.exp(lp)
            return
        rest = sum(ns[i + 1:])
        for a in range(max(0, left - rest), min(ns[i], left) + 1):
            rec(i + 1, left - a, logp + lc(ns[i], a))
    rec(0, K, 0.0)
    return float(min(1.0, acc[0]))


def multi_group_p(ks, ns):
    """Chi-square test across groups, or the Fisher-Freeman-Halton exact test when any expected count is below 5."""
    tab = np.array([[k, n - k] for k, n in zip(ks, ns)])
    if not (tab.sum(axis=0) > 0).all():
        return None, 'not estimable'
    if (stats.contingency.expected_freq(tab) < 5).any():
        return exact_rx2(ks, ns), 'Fisher-Freeman-Halton exact'
    return float(stats.chi2_contingency(tab, correction=False)[1]), 'chi-square'


def trend_p(ks, ns):
    """Cochran-Armitage test for trend across ordered groups (two-sided)."""
    ks = np.array(ks, float)
    ns = np.array(ns, float)
    s = np.arange(len(ks), dtype=float)
    N = ns.sum()
    p = ks.sum() / N
    T = (s * (ks - ns * p)).sum()
    var = p * (1 - p) * ((ns * s * s).sum() - (ns * s).sum() ** 2 / N)
    if var <= 0:
        return float('nan')
    return float(2 * (1 - stats.norm.cdf(abs(T / math.sqrt(var)))))


def load(path=None):
    path = path or os.path.join(HERE, 'equity_items.csv')
    data = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['included_in_analysis'] != 'Yes':
                continue
            d = dict(r)
            d['model_no'] = int(r['model_no'])
            d['year'] = int(r['year'])
            d['pct_female'] = float(r['pct_female_development']) if r['pct_female_development'] != '' else None
            d['any_us'] = r['any_us_data'] == 'Yes'
            d['journal_group'] = 'Digital health' if r['journal'] in DIGITAL else ('Multidisciplinary science' if r['journal'] in MULTIDISCIPLINARY else 'General or specialty medical')
            d['journal_family'] = journal_family(r['journal'])
            d['mixed_sex'] = r['sex_reported'] != 'Single-sex'
            d['any_sub'] = any(r[x] == 'Yes' for x in ('performance_by_sex', 'performance_by_age', 'performance_by_race_ethnicity', 'performance_by_socioeconomic'))
            d['n_reported'] = sum([r['sex_reported'] in ('Yes', 'Single-sex'), r['age_reported'] == 'Yes', r['race_ethnicity_reported'] == 'Yes', r['socioeconomic_reported'] == 'Yes'])
            data.append(d)
    return data


def analyse(data):
    N = len(data)

    def cnt(f, rows=None):
        return sum(1 for d in (data if rows is None else rows) if f(d))

    mixed = [d for d in data if d['mixed_sex']]
    single = [d for d in data if not d['mixed_sex']]
    R = OrderedDict(N=N)
    R['journals'] = OrderedDict(Counter(d['journal_family'] for d in data).most_common())
    R['journals_all'] = OrderedDict(sorted(Counter(d['journal'] for d in data).items(), key=lambda x: (-x[1], x[0])))
    R['n_journals'] = len(R['journals_all'])
    R['journal_group'] = dict(Counter(d['journal_group'] for d in data))
    R['years'] = dict(sorted(Counter(d['year'] for d in data).items()))
    R['development_country'] = OrderedDict(Counter(d['development_country'] for d in data).most_common())
    R['any_us'] = prop(cnt(lambda d: d['any_us']), N)
    R['income'] = OrderedDict((g, prop(cnt(lambda d, g=g: d['income_group'] == g), N)) for g in ('HIC', 'UMIC', 'LMIC or LIC', 'Mixed', 'Not reported'))
    R['ext'] = OrderedDict((g, prop(cnt(lambda d, g=g: d['external_validation_new_country'] == g), N)) for g in ('Yes', 'No', 'No external validation', 'Unclear'))
    R['n_mixed_sex'] = len(mixed)
    R['n_single_sex'] = len(single)
    R['single_sex'] = dict(Counter(d['single_sex_cohort'] for d in single))

    ITEMS = OrderedDict([
        ('sex_reported', ('Sex', lambda d: d['sex_reported'] == 'Yes', mixed)),
        ('age_reported', ('Age', lambda d: d['age_reported'] == 'Yes', data)),
        ('race_reported', ('Race or ethnicity', lambda d: d['race_ethnicity_reported'] == 'Yes', data)),
        ('ses_reported', ('Socioeconomic measure', lambda d: d['socioeconomic_reported'] == 'Yes', data)),
        ('sub_sex', ('Sex', lambda d: d['performance_by_sex'] == 'Yes', mixed)),
        ('sub_age', ('Age', lambda d: d['performance_by_age'] == 'Yes', data)),
        ('sub_race', ('Race or ethnicity', lambda d: d['performance_by_race_ethnicity'] == 'Yes', data)),
        ('sub_ses', ('Socioeconomic measure or country income group', lambda d: d['performance_by_socioeconomic'] == 'Yes', data)),
        ('any_sub', ('Any demographic subgroup', lambda d: d['any_sub'], data)),
        ('sub_cal', ('Calibration reported by subgroup', lambda d: d['calibration_by_subgroup'] == 'Yes', data)),
        ('fair', ('Fairness metric or bias mitigation method', lambda d: d['fairness_metric_or_mitigation'] == 'Yes', data)),
        ('equity', ('Equity or bias discussed', lambda d: d['equity_or_bias_discussed'] == 'Yes', data)),
        ('ext_new_country', ('External validation in a new country', lambda d: d['external_validation_new_country'] == 'Yes', data)),
    ])
    R['items'] = OrderedDict()
    for key, (label, f, rows) in ITEMS.items():
        p = prop(cnt(f, rows), len(rows))
        p['label'] = label
        R['items'][key] = p
    R['n_reported_dist'] = dict(sorted(Counter(d['n_reported'] for d in data).items()))
    R['all4_reported'] = prop(cnt(lambda d: d['n_reported'] == 4), N)

    pf = np.array([d['pct_female'] for d in data if d['pct_female'] is not None], float)
    R['pct_female'] = OrderedDict(n=int(len(pf)), median=round(float(np.median(pf)), 1), q1=round(float(np.percentile(pf, 25)), 1), q3=round(float(np.percentile(pf, 75)), 1),
                                  min=round(float(pf.min()), 1), max=round(float(pf.max()), 1), lt40=prop(int((pf < 40).sum()), len(pf)),
                                  b4060=prop(int(((pf >= 40) & (pf <= 60)).sum()), len(pf)), gt60=prop(int((pf > 60).sum()), len(pf)), lt50=prop(int((pf < 50).sum()), len(pf)))
    R['sex_reported_without_value'] = cnt(lambda d: d['sex_reported'] == 'Yes' and d['pct_female'] is None)
    R['sub_sex_by_pct_female'] = OrderedDict()
    for name, f in (('lt40', lambda p: p < 40), ('40to60', lambda p: 40 <= p <= 60), ('gt60', lambda p: p > 60)):
        rr = [d for d in data if d['pct_female'] is not None and f(d['pct_female'])]
        R['sub_sex_by_pct_female'][name] = prop(cnt(lambda d: d['performance_by_sex'] == 'Yes', rr), len(rr))
    R['sub_sex_by_pct_female_p'] = multi_group_p([v['k'] for v in R['sub_sex_by_pct_female'].values()], [v['n'] for v in R['sub_sex_by_pct_female'].values()])

    def joint(rep, sub, rows):
        return OrderedDict(n=len(rows), both=cnt(lambda d: rep(d) and sub(d), rows), characteristic_only=cnt(lambda d: rep(d) and not sub(d), rows),
                           performance_only=cnt(lambda d: (not rep(d)) and sub(d), rows), neither=cnt(lambda d: (not rep(d)) and not sub(d), rows),
                           performance_among_reported=prop(cnt(lambda d: rep(d) and sub(d), rows), cnt(rep, rows)))
    R['joint'] = OrderedDict(
        sex=joint(ITEMS['sex_reported'][1], ITEMS['sub_sex'][1], mixed), age=joint(ITEMS['age_reported'][1], ITEMS['sub_age'][1], data),
        race=joint(ITEMS['race_reported'][1], ITEMS['sub_race'][1], data), ses=joint(ITEMS['ses_reported'][1], ITEMS['sub_ses'][1], data))
    anysub = [d for d in data if d['any_sub']]
    R['n_subgroup_attributes'] = dict(sorted(Counter(sum(d[x] == 'Yes' for x in ('performance_by_sex', 'performance_by_age', 'performance_by_race_ethnicity', 'performance_by_socioeconomic')) for d in data).items()))
    R['cal_among_any_sub'] = prop(cnt(ITEMS['sub_cal'][1], anysub), len(anysub))
    eq = [d for d in data if ITEMS['equity'][1](d)]
    neq = [d for d in data if not ITEMS['equity'][1](d)]
    R['any_sub_among_equity'] = prop(cnt(lambda d: d['any_sub'], eq), len(eq))
    R['any_sub_among_no_equity'] = prop(cnt(lambda d: d['any_sub'], neq), len(neq))
    R['any_sub_equity_p'] = two_group_p(cnt(lambda d: d['any_sub'], eq), len(eq), cnt(lambda d: d['any_sub'], neq), len(neq))
    R['equity_without_subgroup'] = prop(cnt(lambda d: not d['any_sub'], eq), len(eq))
    R['fair_among_equity'] = prop(cnt(ITEMS['fair'][1], eq), len(eq))

    def strat(groups):
        out = OrderedDict()
        for key, (label, f, rows) in ITEMS.items():
            out[key] = OrderedDict((g, prop(cnt(f, [d for d in rows if gf(d)]), cnt(gf, rows))) for g, gf in groups.items())
        return out
    US = OrderedDict([('US data', lambda d: d['any_us']), ('No US data', lambda d: not d['any_us'])])
    YR = OrderedDict([(str(y), (lambda d, y=y: d['year'] == y)) for y in YEARS])
    JG = OrderedDict([(g, (lambda d, g=g: d['journal_group'] == g)) for g in GROUPS])
    JN = OrderedDict([(j, (lambda d, j=j: d['journal_family'] == j)) for j in R['journals']])
    INC = OrderedDict([('HIC', lambda d: d['income_group'] == 'HIC'), ('UMIC', lambda d: d['income_group'] == 'UMIC'), ('LMIC, LIC or mixed', lambda d: d['income_group'] in ('LMIC or LIC', 'Mixed'))])
    DEV = OrderedDict([('United States', lambda d: d['development_country'] == 'USA'), ('China', lambda d: d['development_country'] == 'China'), ('Other', lambda d: d['development_country'] not in ('USA', 'China'))])
    R['by_us'], R['by_year'], R['by_journal_group'], R['by_journal'], R['by_income'], R['by_dev'] = strat(US), strat(YR), strat(JG), strat(JN), strat(INC), strat(DEV)
    R['group_n'] = OrderedDict(us={g: cnt(f) for g, f in US.items()}, year={g: cnt(f) for g, f in YR.items()}, journal_group={g: cnt(f) for g, f in JG.items()},
                               income={g: cnt(f) for g, f in INC.items()}, dev={g: cnt(f) for g, f in DEV.items()})
    R['p_us'], R['p_year_trend'], R['p_journal_group'], R['p_dev'] = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    for key in ITEMS:
        a, b = R['by_us'][key]['US data'], R['by_us'][key]['No US data']
        R['p_us'][key] = two_group_p(a['k'], a['n'], b['k'], b['n'])
        ys = [R['by_year'][key][str(y)] for y in YEARS]
        R['p_year_trend'][key] = trend_p([y['k'] for y in ys], [y['n'] for y in ys])
        gj = [R['by_journal_group'][key][g] for g in GROUPS]
        R['p_journal_group'][key] = multi_group_p([x['k'] for x in gj], [x['n'] for x in gj])
        gd = [R['by_dev'][key][g] for g in DEV]
        R['p_dev'][key] = multi_group_p([x['k'] for x in gd], [x['n'] for x in gd])

    def by_year(f, rows):
        out = OrderedDict((str(y), prop(cnt(lambda d, y=y: d['year'] == y and f(d), rows), cnt(lambda d, y=y: d['year'] == y, rows))) for y in YEARS)
        return out, trend_p([v['k'] for v in out.values()], [v['n'] for v in out.values()])
    usd = [d for d in data if d['any_us']]
    nus = [d for d in data if not d['any_us']]
    usdev = [d for d in data if d['development_country'] == 'USA']
    R['race_us_by_year'], R['race_us_trend_p'] = by_year(ITEMS['race_reported'][1], usd)
    R['race_nonus_by_year'], R['race_nonus_trend_p'] = by_year(ITEMS['race_reported'][1], nus)
    R['race_usdev_by_year'], R['race_usdev_trend_p'] = by_year(ITEMS['race_reported'][1], usdev)
    R['equity_us_by_year'], R['equity_us_trend_p'] = by_year(ITEMS['equity'][1], usd)
    R['us_share_by_year'] = OrderedDict((str(y), prop(cnt(lambda d, y=y: d['year'] == y, usd), cnt(lambda d, y=y: d['year'] == y))) for y in YEARS)
    R['us_share_trend_p'] = trend_p([v['k'] for v in R['us_share_by_year'].values()], [v['n'] for v in R['us_share_by_year'].values()])

    def med(rows):
        x = np.array([d['pct_female'] for d in rows if d['pct_female'] is not None], float)
        return OrderedDict(n=int(len(x)), median=round(float(np.median(x)), 1), q1=round(float(np.percentile(x, 25)), 1), q3=round(float(np.percentile(x, 75)), 1))
    R['pct_female_by_us'] = {g: med([d for d in data if f(d)]) for g, f in US.items()}
    R['pct_female_by_income'] = {g: med([d for d in data if f(d)]) for g, f in INC.items()}
    R['fairness_models'] = [(d['model_no'], d['first_author'], d['year'], d['journal']) for d in data if ITEMS['fair'][1](d)]
    R['calibration_by_subgroup_models'] = [(d['model_no'], d['first_author'], d['year'], d['journal']) for d in data if ITEMS['sub_cal'][1](d)]
    return R


if __name__ == '__main__':
    data = load()
    R = analyse(data)
    with open(os.path.join(HERE, 'equity_results.json'), 'w') as f:
        json.dump(R, f, indent=1)
    for key, p in R['items'].items():
        print('%-16s %-48s %3d/%3d (%.1f%%; 95%% CI, %.1f%%-%.1f%%)' % (key, p['label'], p['k'], p['n'], p['pct'], p['lo'], p['hi']))
