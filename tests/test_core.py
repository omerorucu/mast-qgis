# -*- coding: utf-8 -*-
"""
Unit tests for the MAST statistical core.

Run from the plugins directory:

    python -m mast.tests.test_core

or with pytest:

    pytest mast/tests/test_core.py

The suite imports only ``mast.core.stats`` (NumPy + SciPy), so it runs outside
QGIS.

Besides checking each estimator against an independent reference
(``scipy.stats.rankdata``, ``theilslopes``, ``numpy.polyfit``, brute-force
enumeration), the suite pins down the choices where a plausible-looking
shortcut silently produces wrong numbers.  Those tests carry a WHY note:

  * ``test_ita_is_a_rate``        — ITA must be divided by the half-period
                                    centroid separation.  Omitting it returns
                                    a level difference ~n/2 times larger,
                                    which cannot be averaged with Sen or OLS.
  * ``test_hr_no_inflation_*``    — the Hamed & Rao factor must be measured on
                                    the detrended series, or the trend inflates
                                    its own variance and the correction
                                    suppresses the signal it should protect.
  * ``test_ensemble_is_unbiased`` — the end-to-end consequence of both.
  * ``test_ties_change_variance`` — the no-ties variance formula is not
                                    interchangeable with the tie-aware one.
  * ``test_exact_small_n``        — the normal approximation cannot reach
                                    p < 0.05 at n = 3 or n = 4.
  * ``test_pairwise_deletion``    — a gap must cost only the pairs it touches,
                                    not the whole pixel.
"""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
from scipy import stats as sps

from ..core import stats as st


def col(v):
    """Shape a 1-D series into the engine's (n, 1) pixel-matrix layout."""
    a = np.asarray(v, dtype=np.float64).reshape(-1, 1)
    return a, np.isfinite(a)


class TestRanking(unittest.TestCase):

    def test_average_ranks_matches_scipy(self):
        rng = np.random.default_rng(7)
        raw = np.round(rng.normal(size=(12, 40)), 1)     # forces many ties
        X, v = raw, np.isfinite(raw)
        got = st.average_ranks(X, v)
        for j in range(X.shape[1]):
            np.testing.assert_allclose(got[:, j], sps.rankdata(X[:, j]))

    def test_average_ranks_ignores_missing(self):
        X = np.array([[1.0], [np.nan], [3.0], [2.0]])
        v = np.isfinite(X)
        got = st.average_ranks(X, v)
        self.assertTrue(math.isnan(got[1, 0]))
        np.testing.assert_allclose(got[[0, 2, 3], 0], [1.0, 3.0, 2.0])

    def test_tie_term_matches_bruteforce(self):
        rng = np.random.default_rng(3)
        X = np.round(rng.normal(size=(10, 25)), 0)
        v = np.isfinite(X)
        got = st.tie_correction_term(X, v)
        for j in range(X.shape[1]):
            _, counts = np.unique(X[:, j], return_counts=True)
            want = sum(t * (t - 1) * (2 * t + 5) for t in counts)
            self.assertAlmostEqual(got[j], want, places=9)


class TestMannKendall(unittest.TestCase):

    def test_s_statistic_bruteforce(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(9, 30))
        X[rng.random(X.shape) < 0.2] = np.nan
        v = np.isfinite(X)
        S, npair = st.mk_s_statistic(X, v)
        n = X.shape[0]
        for j in range(X.shape[1]):
            s = 0.0
            c = 0
            for i in range(n - 1):
                for k in range(i + 1, n):
                    if v[i, j] and v[k, j]:
                        s += np.sign(X[k, j] - X[i, j])
                        c += 1
            self.assertAlmostEqual(S[j], s, places=9)
            self.assertEqual(int(npair[j]), c)

    def test_variance_tie_free_formula(self):
        m = np.array([10.0])
        got = st.mk_variance(m, np.zeros(1))
        self.assertAlmostEqual(got[0], 10 * 9 * 25 / 18.0)

    def test_ties_change_variance(self):
        """WHY: the no-ties formula is not interchangeable with this one."""
        X, v = col([1, 1, 1, 2, 2, 3, 3, 3, 3])
        m = v.sum(axis=0).astype(float)
        tie = st.tie_correction_term(X, v)
        self.assertGreater(tie[0], 0.0)
        var_ties = st.mk_variance(m, tie)[0]
        var_none = st.mk_variance(m, np.zeros(1))[0]
        self.assertLess(var_ties, var_none)
        # Hand value: groups of 3, 2, 4
        want = (9 * 8 * 23 - (3 * 2 * 11 + 2 * 1 * 9 + 4 * 3 * 13)) / 18.0
        self.assertAlmostEqual(var_ties, want, places=9)

    def test_exact_table_against_enumeration(self):
        for m in (5, 6, 7):
            table = st.exact_mk_pvalue_table(m)
            C = m * (m - 1) // 2
            counts = np.zeros(C + 1)
            for perm in itertools.permutations(range(m)):
                s = sum(np.sign(perm[k] - perm[i])
                        for i in range(m - 1) for k in range(i + 1, m))
                counts[(C - int(s)) // 2] += 1
            total = counts.sum()
            for I in range(C + 1):
                S = C - 2 * I
                want = counts[np.abs(C - 2 * np.arange(C + 1))
                              >= abs(S)].sum() / total
                self.assertAlmostEqual(table[I], want, places=12,
                                       msg=f"m={m} S={S}")

    def test_exact_small_n(self):
        """WHY: the normal approximation is unusable below n = 5."""
        # n = 3, perfectly increasing -> exact p = 2/6
        X, v = col([1.0, 2.0, 3.0])
        m = v.sum(axis=0).astype(float)
        S, _ = st.mk_s_statistic(X, v)
        tie = st.tie_correction_term(X, v)
        var = st.mk_variance(m, tie)
        _, p, ex = st.mk_pvalue(S, var, m, tie)
        self.assertTrue(ex[0])
        self.assertAlmostEqual(p[0], 2.0 / 6.0, places=12)

        # n = 4 -> 2/24
        X, v = col([1.0, 2.0, 3.0, 4.0])
        m = v.sum(axis=0).astype(float)
        S, _ = st.mk_s_statistic(X, v)
        tie = st.tie_correction_term(X, v)
        _, p, _ = st.mk_pvalue(S, st.mk_variance(m, tie), m, tie)
        self.assertAlmostEqual(p[0], 2.0 / 24.0, places=12)

        # The normal approximation these replace can never reach 0.05 there.
        _, p_norm, _ = st.mk_pvalue(S, st.mk_variance(m, tie), m, tie,
                                    use_exact=False)
        self.assertGreater(p_norm[0], 0.05)

    def test_exact_not_used_when_variance_corrected(self):
        X, v = col([1.0, 2.0, 3.0, 4.0, 5.0])
        m = v.sum(axis=0).astype(float)
        S, _ = st.mk_s_statistic(X, v)
        tie = st.tie_correction_term(X, v)
        var = st.mk_variance(m, tie) * 2.0          # pretend H&R inflated it
        _, _, ex = st.mk_pvalue(S, var, m, tie)
        self.assertFalse(ex[0])

    def test_exact_not_used_with_ties(self):
        X, v = col([1.0, 1.0, 2.0, 3.0, 4.0])
        m = v.sum(axis=0).astype(float)
        S, _ = st.mk_s_statistic(X, v)
        tie = st.tie_correction_term(X, v)
        _, _, ex = st.mk_pvalue(S, st.mk_variance(m, tie), m, tie)
        self.assertFalse(ex[0])


class TestTheilSen(unittest.TestCase):

    def test_matches_scipy(self):
        rng = np.random.default_rng(5)
        years = np.arange(2000, 2015, dtype=float)
        for _ in range(20):
            y = 0.3 * (years - 2000) + rng.normal(0, 1.0, years.size)
            X, v = col(y)
            got = st.theil_sen_slope(X, v, years)[0]
            want = sps.theilslopes(y, years)[0]
            self.assertAlmostEqual(got, want, places=9)

    def test_pairwise_deletion(self):
        """WHY: a gap must cost only the pairs it touches, not the pixel."""
        years = np.arange(2000, 2010, dtype=float)
        y = 2.0 * (years - 2000) + 5.0
        y[4] = np.nan
        X, v = col(y)
        got = st.theil_sen_slope(X, v, years)[0]
        self.assertAlmostEqual(got, 2.0, places=9)

        S, npair = st.mk_s_statistic(X, v)
        self.assertEqual(int(npair[0]), 9 * 8 // 2)      # 9 valid obs
        self.assertEqual(int(S[0]), 9 * 8 // 2)


class TestHamedRao(unittest.TestCase):

    def test_hr_no_inflation_on_independent_trend(self):
        """
        WHY: the factor must be measured on the detrended series.

        With independent noise the inflation factor must sit at 1 no matter
        how strong the trend.  Measured on the raw series a trend alone drives
        the median factor to about 2 and shrinks Z by roughly 29 %, so the
        correction would destroy exactly the signal it is meant to protect.
        """
        rng = np.random.default_rng(0)
        years = np.arange(2000, 2020, dtype=float)
        n = years.size
        V = 400
        X = (0.05 * (years - 2000)[:, None]
             + rng.normal(0, 0.3, size=(n, V)))
        v = np.isfinite(X)
        sen = st.theil_sen_slope(X, v, years)
        factor, _ = st.hamed_rao_inflation(X, v, years, sen)
        self.assertLess(abs(float(np.median(factor)) - 1.0), 0.10)
        self.assertLess(abs(float(np.mean(factor)) - 1.0), 0.15)

    def test_hr_no_inflation_without_trend(self):
        rng = np.random.default_rng(1)
        years = np.arange(2000, 2020, dtype=float)
        X = rng.normal(0, 1.0, size=(years.size, 400))
        v = np.isfinite(X)
        sen = st.theil_sen_slope(X, v, years)
        factor, _ = st.hamed_rao_inflation(X, v, years, sen)
        self.assertLess(abs(float(np.median(factor)) - 1.0), 0.10)

    def test_hr_inflates_on_ar1(self):
        """A genuinely autocorrelated series must inflate the variance."""
        rng = np.random.default_rng(2)
        years = np.arange(2000, 2030, dtype=float)
        n, V, phi = years.size, 400, 0.8
        e = rng.normal(0, 1.0, size=(n, V))
        X = np.empty((n, V))
        X[0] = e[0]
        for k in range(1, n):
            X[k] = phi * X[k - 1] + e[k]
        v = np.isfinite(X)
        sen = st.theil_sen_slope(X, v, years)
        factor, used = st.hamed_rao_inflation(X, v, years, sen)
        self.assertGreater(float(np.median(factor)), 1.5)
        self.assertGreater(float(used.mean()), 0.5)

    def test_hr_factor_floor(self):
        """
        WHY: chance negative autocorrelation must not shrink Var(S).

        On white noise some pixels show a significant negative lag; the
        unrestricted factor then drops below 1 and the test becomes
        anti-conservative.  The default floor keeps the factor at >= 1, and
        min_factor=0.1 still exposes the unrestricted form.
        """
        rng = np.random.default_rng(3)
        years = np.arange(1985, 2025, dtype=float)
        X = rng.normal(0, 1.0, size=(years.size, 2000))
        v = np.isfinite(X)
        sen = st.theil_sen_slope(X, v, years)
        default, _ = st.hamed_rao_inflation(X, v, years, sen)
        free, _ = st.hamed_rao_inflation(X, v, years, sen, min_factor=0.1)
        self.assertGreaterEqual(float(default.min()), 1.0)
        self.assertLess(float(free.min()), 1.0)
        self.assertTrue(np.allclose(default, np.maximum(free, 1.0)))

    def test_calendar_positions(self):
        """Annual record without 2012, five-year composites, fallback."""
        yrs = np.array([y for y in range(1985, 2026) if y != 2012], float)
        pos = st.calendar_positions(yrs)
        self.assertEqual(int(pos[-1]), 40)
        self.assertNotIn(27, pos.tolist())
        self.assertEqual(st.calendar_positions(np.arange(1985, 2026, 5.0)).tolist(), list(range(9)))
        self.assertEqual(st.calendar_positions(np.array([2000.5, 2001.25, 2003.0])).tolist(), [0, 1, 2])

    def test_hr_calendar_equals_published_on_complete_series(self):
        """
        WHY: for a complete, regularly spaced series the calendar version must
        be exactly the published Hamed & Rao factor (lag = offset, pairs = n - k).
        """
        rng = np.random.default_rng(4)
        years = np.arange(1985, 2025, dtype=float)
        e = rng.normal(0, 1.0, size=(years.size, 500))
        X = np.empty_like(e); X[0] = e[0]
        for k in range(1, years.size):
            X[k] = 0.6 * X[k - 1] + e[k]
        v = np.isfinite(X)
        sen = st.theil_sen_slope(X, v, years)
        cal, _ = st.hamed_rao_inflation(X, v, years, sen, min_factor=0.1)
        lay, _ = st.hamed_rao_inflation(X, v, years, sen, min_factor=0.1,
                                        positions=np.arange(years.size))
        self.assertTrue(np.allclose(cal, lay))

    def test_lag1_skips_absent_year(self):
        """
        WHY: a year missing from the whole stack must not make its neighbours
        a lag-1 pair (2011 and 2013 are two years apart).
        """
        yrs = np.array([2009, 2010, 2011, 2013, 2014, 2015], float)
        pos = st.calendar_positions(yrs)
        i, j = st._lag_pairs(pos, 1)
        pairs = {(int(yrs[a]), int(yrs[b])) for a, b in zip(i, j)}
        self.assertNotIn((2011, 2013), pairs)
        self.assertEqual(len(pairs), 4)
        i2, j2 = st._lag_pairs(pos, 2)
        self.assertIn((2011, 2013), {(int(yrs[a]), int(yrs[b])) for a, b in zip(i2, j2)})

    def test_lag_without_pairs_is_ignored(self):
        """
        WHY: when gaps remove every pair at a lag (here only even years are
        valid, so no two values are one year apart) that lag must contribute
        nothing, rather than pairing values two years apart as lag 1.
        """
        years = np.arange(2000, 2012, dtype=float)
        rng = np.random.default_rng(5)
        X = rng.normal(0, 1.0, size=(years.size, 1))
        X[1::2] = np.nan                       # only even years: no lag-1 pair exists
        v = np.isfinite(X)
        ranks = st.average_ranks(X, v)
        rho, cnt = st.rank_acf(ranks, v, 1, st.calendar_positions(years))
        self.assertEqual(float(cnt[0]), 0.0)
        self.assertEqual(float(rho[0]), 0.0)

    def test_detrend_removes_slope(self):
        years = np.arange(2000, 2012, dtype=float)
        y = 3.0 * years - 17.0
        X, v = col(y)
        sen = st.theil_sen_slope(X, v, years)
        d = st.detrend(X, v, years, sen)
        self.assertLess(float(np.nanstd(d)), 1e-8)


class TestITA(unittest.TestCase):

    def test_ita_is_a_rate(self):
        """
        WHY: ITA must be normalised to a rate.

        The unnormalised ``median(sorted2 - sorted1)`` is a level difference
        larger than the per-year slope by a factor of ~n/2 (10x at n = 20),
        so it cannot be compared with or averaged against Sen and OLS slopes.
        """
        years = np.arange(2000, 2020, dtype=float)
        beta = 0.05
        y = beta * (years - 2000) + 3.0
        X, v = col(y)
        self.assertAlmostEqual(st.ita_slope(X, v, years)[0], beta, places=9)

        # The old, unnormalised quantity for the same series, for contrast.
        mid = years.size // 2
        old = float(np.median(np.sort(y[mid:2 * mid]) - np.sort(y[:mid])))
        self.assertAlmostEqual(old / beta, years.size / 2.0, places=6)

    def test_ita_matches_sen_2012_formula(self):
        rng = np.random.default_rng(4)
        years = np.arange(2000, 2024, dtype=float)
        n = years.size
        y = 0.02 * (years - 2000) + rng.normal(0, 0.01, n)
        X, v = col(y)
        got = st.ita_slope(X, v, years)[0]
        mid = n // 2
        sen2012 = 2.0 * (y[mid:].mean() - y[:mid].mean()) / n
        self.assertLess(abs(got - sen2012), 0.25 * abs(sen2012))

    def test_ita_handles_gaps(self):
        years = np.arange(2000, 2020, dtype=float)
        y = 0.05 * (years - 2000)
        y[3] = np.nan
        y[15] = np.nan
        X, v = col(y)
        self.assertLess(abs(st.ita_slope(X, v, years)[0] - 0.05), 0.02)

    def test_ita_sign(self):
        years = np.arange(2000, 2016, dtype=float)
        X, v = col(-0.4 * (years - 2000))
        self.assertLess(st.ita_slope(X, v, years)[0], 0)


class TestOLSAndCurvature(unittest.TestCase):

    def test_ols_matches_polyfit(self):
        rng = np.random.default_rng(9)
        years = np.arange(1990, 2010, dtype=float)
        for _ in range(15):
            y = rng.normal(size=years.size) + 0.2 * years
            X, v = col(y)
            self.assertAlmostEqual(st.ols_slope(X, v, years)[0],
                                   np.polyfit(years, y, 1)[0], places=8)

    def test_ols_with_gaps(self):
        years = np.arange(1990, 2010, dtype=float)
        y = 0.7 * years + 3.0
        y[[2, 11]] = np.nan
        X, v = col(y)
        self.assertAlmostEqual(st.ols_slope(X, v, years)[0], 0.7, places=8)

    def test_curvature_recovers_quadratic(self):
        years = np.arange(2000, 2020, dtype=float)
        tc = years - years.mean()
        y = 1.0 + 0.3 * tc + 0.05 * tc ** 2
        X, v = col(y)
        c, p = st.quadratic_curvature(X, v, years)
        self.assertAlmostEqual(c[0], 0.05, places=8)
        self.assertLess(p[0], 1e-6)

    def test_curvature_null_on_linear_noise(self):
        rng = np.random.default_rng(6)
        years = np.arange(2000, 2020, dtype=float)
        X = (0.1 * (years - 2000))[:, None] + rng.normal(0, 0.5, (20, 500))
        v = np.isfinite(X)
        _, p = st.quadratic_curvature(X, v, years)
        # p-values must be roughly uniform -> ~5 % below 0.05
        self.assertLess(abs(float(np.mean(p < 0.05)) - 0.05), 0.03)

    def test_curvature_with_gaps(self):
        years = np.arange(2000, 2020, dtype=float)
        tc = years - years.mean()
        y = 2.0 - 0.1 * tc + 0.02 * tc ** 2
        y[[1, 9, 17]] = np.nan
        X, v = col(y)
        c, _ = st.quadratic_curvature(X, v, years)
        self.assertAlmostEqual(c[0], 0.02, places=8)


class TestCTE(unittest.TestCase):

    def test_cte_is_a_rate(self):
        years = np.arange(2000, 2020, dtype=float)
        beta = 0.25
        X, v = col(beta * (years - 2000))
        s, _ = st.cte_slope(X, v, years)
        self.assertAlmostEqual(s[0], beta, places=9)

    def test_effective_sample_size_deflates_df(self):
        rng = np.random.default_rng(8)
        years = np.arange(2000, 2020, dtype=float)
        n, V, phi = years.size, 600, 0.85
        e = rng.normal(0, 1.0, size=(n, V))
        X = np.empty((n, V))
        X[0] = e[0]
        for k in range(1, n):
            X[k] = phi * X[k - 1] + e[k]
        v = np.isfinite(X)
        sen = st.theil_sen_slope(X, v, years)
        ranks = st.average_ranks(st.detrend(X, v, years, sen), v)
        rho1, _ = st.rank_acf(ranks, v, 1)

        _, p_plain = st.cte_slope(X, v, years)
        _, p_corr = st.cte_slope(X, v, years, rho1=rho1)
        # Under AR(1) the uncorrected Welch test over-rejects; the effective
        # sample size must move the rejection rate toward nominal.
        self.assertGreater(float(np.mean(p_plain < 0.05)),
                           float(np.mean(p_corr < 0.05)))

    def test_cte_with_gaps(self):
        years = np.arange(2000, 2020, dtype=float)
        y = 0.1 * (years - 2000)
        y[[0, 13]] = np.nan
        X, v = col(y)
        s, _ = st.cte_slope(X, v, years)
        self.assertTrue(np.isfinite(s[0]))


class TestFDR(unittest.TestCase):

    def test_known_example(self):
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.060,
                      0.074, 0.205, 0.212, 0.216])
        got = st.benjamini_hochberg(p)
        m = p.size
        want = np.minimum.accumulate(
            (np.sort(p) * m / np.arange(1, m + 1))[::-1])[::-1]
        np.testing.assert_allclose(np.sort(got), np.minimum(want, 1.0))

    def test_monotone_and_bounded(self):
        rng = np.random.default_rng(12)
        p = rng.random(5000)
        q = st.benjamini_hochberg(p)
        self.assertTrue(np.all(q >= 0) and np.all(q <= 1))
        self.assertTrue(np.all(q >= p - 1e-12))
        order = np.argsort(p)
        self.assertTrue(np.all(np.diff(q[order]) >= -1e-12))

    def test_controls_false_discoveries_under_null(self):
        rng = np.random.default_rng(13)
        p = rng.random(20000)                       # all null
        q = st.benjamini_hochberg(p)
        self.assertLessEqual(int((q <= 0.05).sum()), 20)
        self.assertGreater(int((p <= 0.05).sum()), 800)   # raw alpha fails

    def test_nan_passthrough(self):
        p = np.array([0.01, np.nan, 0.5])
        q = st.benjamini_hochberg(p)
        self.assertTrue(math.isnan(q[1]))
        self.assertTrue(np.isfinite(q[0]) and np.isfinite(q[2]))


class TestEnsembleDimensions(unittest.TestCase):

    def test_ensemble_is_unbiased(self):
        """
        WHY: the ensemble is only meaningful if its members are commensurate.

        The weighted mean of Sen, OLS and ITA must recover the true slope.
        With an unnormalised ITA term the same weights overestimate it by
        about 220 % at n = 20.
        """
        rng = np.random.default_rng(0)
        years = np.arange(2000, 2020, dtype=float)
        n, V, beta = years.size, 800, 0.05
        X = beta * (years - 2000)[:, None] + rng.normal(0, 0.3, (n, V))
        v = np.isfinite(X)

        sen = st.theil_sen_slope(X, v, years)
        ols = st.ols_slope(X, v, years)
        ita = st.ita_slope(X, v, years)
        w = np.array([0.40, 0.35, 0.25])
        ens = w[0] * sen + w[1] * ols + w[2] * ita

        self.assertLess(abs(float(np.mean(ens)) - beta), 0.05 * beta)
        for arr in (sen, ols, ita):
            self.assertLess(abs(float(np.mean(arr)) - beta), 0.10 * beta)


def _suite():
    loader = unittest.TestLoader()
    return loader.loadTestsFromModule(__import__(__name__, fromlist=['*']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
