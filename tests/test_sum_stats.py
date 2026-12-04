import contextlib
import gzip
import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from rvlrs import ScoreSumStats
from rvlrs.sum_stats import UNSUPPORTED_CHROMOSOME, _normalize_chrom

REGENIE_OUTPUT = '''CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ N TEST BETA SE CHISQ LOG10P EXTRA
1 68502 ENSG00000186092.M1.0.01 ref M1.0.01 0.00132626 468988 ADD 0.00418282 0.0505356 0.00685085 0.0296371 NA
1 68502 ENSG00000186092.M2.0.01 ref M2.0.01 5.65046e-05 468988 ADD 0.415842 0.21779 3.64571 1.25016 NA
1 68502 ENSG00000186092.M3.0.01 ref M3.0.01 5.65046e-05 468988 ADD 0.415842 0.21779 3.64571 1.25016 NA
1 68502 ENSG00000186092.M5.singleton ref M5.singleton 5.33063e-06 468988 ADD -0.195918 0.9242 0.0449383 0.0798153 NA
1 68502 ENSG00000186092.M5.0.01 ref M5.0.01 0.0040726 468988 ADD -0.0035133 0.0296437 0.0140464 0.043036 NA
1 686185 ENSG00000284662.M1.0.01 ref M1.0.01 3.7429e-05 467552 ADD -0.0977131 0.340252 0.0824717 0.111273 NA
1 686185 ENSG00000284662.M2.0.01 ref M2.0.01 3.7429e-05 467552 ADD -0.0977131 0.340252 0.0824717 0.111273 NA
1 686185 ENSG00000284662.M3.0.01 ref M3.0.01 3.7429e-05 467552 ADD -0.0977131 0.340252 0.0824717 0.111273 NA
1 934249 ENSG00000187634.M1.singleton ref M1.singleton 4.2645e-05 468988 ADD 0.00189948 0.322562 3.46774e-05 0.00204535 NA
'''

BACKMAN_OUTPUT = '''Name\tchromosome\tbase_pair_location\tother_allele\teffect_allele\tTrait\tCohort\tModel\todds_ratio\tci_lower\tci_upper\tp_value\teffect_allele_frequency\tstandard_error
SAMD11(ENSG00000187634).GENE.M1.0001\t1\t925941\tref\tM1.0001\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t1.001\t0.593786\t1.68748\t0.997011\t0.000288186\t0.266451
SAMD11(ENSG00000187634).GENE.M1.001\t1\t925941\tref\tM1.001\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t0.795068\t0.582239\t1.08569\t0.149098\t0.000810691\t0.158955
SAMD11(ENSG00000187634).GENE.M1.01\t1\t925941\tref\tM1.01\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t0.831113\t0.678194\t1.01851\t0.074564\t0.00188802\t0.103744
SAMD11(ENSG00000187634).GENE.M1.singleton\t1\t925941\tref\tM1.singleton\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t0.993455\t0.337307\t2.92597\t0.990493\t7.00265e-05\t0.55113
SAMD11(ENSG00000187634).GENE.M3.001\t1\t925941\tref\tM3.001\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t0.954485\t0.778007\t1.17099\t0.65516\t0.00187725\t0.104306
NOC2L(ENSG00000188976).GENE.M1.0001\t1\t944203\tref\tM1.0001\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t1.08322\t0.741635\t1.58221\t0.678913\t0.000331049\t0.192747
NOC2L(ENSG00000188976).GENE.M1.001\t1\t944203\tref\tM1.001\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t1.24531\t0.982447\t1.57866\t0.070142\t0.00120451\t0.121004
PERM1(ENSG00000187642).GENE.M1.001\t1\t975198\tref\tM1.001\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t2.31044\t1.30576\t4.08801\t0.003821\t0.000450218\t0.291447
PERM1(ENSG00000187642).GENE.M3.1\t1\t975198\tref\tM3.1\t100390_Tea_consumed_1_Yes_AnyInst__BIN\tUKB_Freeze_450_EUR\tADD-WGR-FIRTH\t0.978225\t0.886876\t1.07898\t0.659824\t0.00917617\t0.0500184
'''

# The three markers carrying the M1.001 mask in BACKMAN_OUTPUT
SAMD11 = 'SAMD11(ENSG00000187634).GENE.M1.001'
NOC2L = 'NOC2L(ENSG00000188976).GENE.M1.001'
PERM1 = 'PERM1(ENSG00000187642).GENE.M1.001'


class TestScoreSumStats(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.m = 100
        cls.n = 20_000

        cls.marker = np.array([f'MARKER{j}' for j in range(cls.m)])
        cls.beta_hat = cls.generator.normal(size=cls.m)
        cls.se_hat = cls.generator.normal(size=cls.m)**2
        cls.R = cls.generator.integers(5, 31, size=cls.m)
        cls.A = cls.generator.integers(0, 5, size=cls.m)

        cls.firth = np.zeros(cls.m, dtype=bool)
        cls.firth[:10] = True

        # Chromosomes are required, and every marker of this fixture is on a supported one
        cls.chrom = np.array([str(1 + j % 22) for j in range(cls.m)])

        cls.sum_stats = ScoreSumStats(cls.marker, cls.chrom, cls.beta_hat, cls.se_hat, cls.R, cls.n)

        cls.output_dir = Path('data/test')
        cls.output_dir.mkdir(parents=True, exist_ok=True)

        cls.regenie_file = cls.output_dir / 'test_sum_stats.regenie.gz'
        with gzip.open(cls.regenie_file, 'wt') as f_out:
            f_out.write(REGENIE_OUTPUT)

        # The Backman format does not report N, so it has to be supplied by the caller
        cls.backman_n = 450_000

        cls.backman_file = cls.output_dir / 'test_sum_stats.backman.tsv'
        with open(cls.backman_file, 'wt') as f_out:
            f_out.write(BACKMAN_OUTPUT)

    def map_idx(self, sum_stats):

        # Indices that map the re-sorted markers of sum_stats back to self.marker
        sorter = np.argsort(sum_stats.marker)

        return sorter[np.searchsorted(sum_stats.marker, self.marker, sorter=sorter)]

    def test_init(self):

        self.assertEqual(len(np.intersect1d(self.sum_stats.marker, self.marker)), self.m, msg='Marker IDs not set correctly')

        map_idx = self.map_idx(self.sum_stats)

        self.assertTrue(np.allclose(self.sum_stats.beta_hat[map_idx], self.beta_hat), msg='Effect sizes not set correctly')
        self.assertTrue(np.allclose(self.sum_stats.se_hat[map_idx], self.se_hat), msg='Standard errors not set correctly')
        self.assertTrue((self.sum_stats.R[map_idx] == self.R).all(), msg='MAC values not set correctly')

        self.assertEqual(self.sum_stats.n, self.n, msg='Number of individuals not set correctly')
        self.assertEqual(self.sum_stats.m, self.m, msg='Number of markers not set correctly')

        self.assertIsNone(self.sum_stats.A, msg='A should default to None')
        self.assertIsNone(self.sum_stats.firth, msg='The Firth mask should default to None')

    def test_init_sorted_by_beta_hat(self):

        self.assertTrue(np.all(np.diff(self.sum_stats.beta_hat) >= 0), msg='Summary statistics are not sorted by effect size')

    def test_init_does_not_mutate_inputs(self):

        marker = np.array(['SNP01', 'SNP02'])
        beta_hat = np.array([0.5, -0.8])
        se_hat = np.array([1.5, 1.3])
        R = np.array([5, 9])

        ScoreSumStats(marker, np.array(['1', '2']), beta_hat, se_hat, R, n=10_000)

        self.assertTrue(np.allclose(beta_hat, np.array([0.5, -0.8])), msg='Effect sizes were mutated in place')
        self.assertTrue(np.allclose(se_hat, np.array([1.5, 1.3])), msg='Standard errors were mutated in place')

    def test_init_with_a_and_firth(self):

        sum_stats = ScoreSumStats(self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, self.n, A=self.A, firth=self.firth)

        map_idx = self.map_idx(sum_stats)

        self.assertTrue((sum_stats.A[map_idx] == self.A).all(), msg='A not sorted alongside the effect sizes')
        self.assertTrue((sum_stats.firth[map_idx] == self.firth).all(), msg='The Firth mask not sorted alongside the effect sizes')

    def test_init_with_the_mean_covariate_values(self):

        # They are normally recovered by fit_contingency_counts, but an object rebuilt
        # from a finished fit carries them in, and they have to be sorted like the rest
        eta_bar_hat = self.generator.normal(size=self.m)

        sum_stats = ScoreSumStats(
            self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, self.n,
            A=self.A, eta_bar_hat=eta_bar_hat
        )

        map_idx = self.map_idx(sum_stats)

        self.assertTrue(np.allclose(sum_stats.eta_bar_hat[map_idx], eta_bar_hat), msg='The mean covariate values are not sorted alongside the effect sizes')

    def test_init_without_the_mean_covariate_values(self):

        self.assertIsNone(self.sum_stats.eta_bar_hat, msg='The mean covariate values should not be set when none are passed')

    def test_S(self):

        map_idx = self.map_idx(self.sum_stats)

        self.assertTrue(np.allclose(self.sum_stats.S[map_idx], self.beta_hat / self.se_hat**2), msg='Score at null incorrect')

    def test_V(self):

        map_idx = self.map_idx(self.sum_stats)

        self.assertTrue(np.allclose(self.sum_stats.V[map_idx], 1 / self.se_hat**2), msg='Fisher information at null incorrect')

    def test_df(self):

        df = self.sum_stats.df

        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), self.m, msg='Data frame contains the wrong number of markers')
        self.assertListEqual(list(df.columns), ['marker', 'chrom', 'beta_hat', 'se_hat', 'S', 'V', 'R', 'z'], msg='Data frame columns are incorrect')

        map_idx = self.map_idx(self.sum_stats)

        self.assertEqual(len(np.intersect1d(df.marker, self.marker)), self.m, msg='Marker IDs not set correctly')
        self.assertTrue(np.allclose(df.beta_hat.values[map_idx], self.beta_hat), msg='Effect sizes not set correctly')
        self.assertTrue(np.allclose(df.se_hat.values[map_idx], self.se_hat), msg='Standard errors not set correctly')
        self.assertTrue((df.R.values[map_idx] == self.R).all(), msg='MAC values not set correctly')
        self.assertTrue(np.allclose(df.S.values[map_idx], self.beta_hat / self.se_hat**2), msg='Score at null incorrect')
        self.assertTrue(np.allclose(df.V.values[map_idx], 1 / self.se_hat**2), msg='Fisher information at null incorrect')
        self.assertTrue(np.allclose(df.z.values[map_idx], self.beta_hat / self.se_hat), msg='Z scores incorrect')

    def test_df_with_a_and_firth(self):

        sum_stats = ScoreSumStats(self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, self.n, A=self.A, firth=self.firth)
        df = sum_stats.df

        self.assertIn('A', df.columns, msg='A missing from the data frame')
        self.assertIn('firth', df.columns, msg='The Firth mask is missing from the data frame')

        map_idx = self.map_idx(sum_stats)

        self.assertTrue((df.A.values[map_idx] == self.A).all(), msg='A not set correctly')
        self.assertTrue((df.firth.values[map_idx] == self.firth).all(), msg='The Firth mask not set correctly')

    def test_sample(self):

        m_sample = 20
        sample = self.sum_stats.sample(jax.random.PRNGKey(0), m_sample)

        self.assertEqual(sample.m, m_sample, msg='Sample contains the wrong number of markers')
        self.assertEqual(sample.n, self.n, msg='Number of individuals not carried through to the sample')
        self.assertEqual(len(np.unique(sample.marker)), m_sample, msg='Markers should be sampled without replacement')
        self.assertEqual(len(np.setdiff1d(sample.marker, self.sum_stats.marker)), 0, msg='Sample contains markers that were not in the original object')

        full = self.sum_stats.df.set_index('marker')

        for marker, beta_hat, se_hat in zip(sample.marker, sample.beta_hat, sample.se_hat):
            self.assertAlmostEqual(float(beta_hat), float(full.beta_hat[marker]), places=5, msg='Effect sizes not paired with their markers after sampling')
            self.assertAlmostEqual(float(se_hat), float(full.se_hat[marker]), places=5, msg='Standard errors not paired with their markers after sampling')

    def test_sample_is_deterministic_given_key(self):

        first = self.sum_stats.sample(jax.random.PRNGKey(7), 10)
        second = self.sum_stats.sample(jax.random.PRNGKey(7), 10)

        self.assertTrue((first.marker == second.marker).all(), msg='Sampling with the same key gave different markers')

    def test_from_regenie_output(self):

        raw, corrected = ScoreSumStats.from_regenie_output(self.regenie_file, mask='M2.0.01', verbose=False)

        expected_marker = np.array(['ENSG00000186092.M2.0.01', 'ENSG00000284662.M2.0.01'])

        self.assertEqual(raw.m, 2, msg='Mask not applied correctly')
        self.assertEqual(len(np.intersect1d(raw.marker, expected_marker)), 2, msg='Marker IDs not set correctly')
        self.assertEqual(raw.n, 468988, msg='Number of individuals not inferred correctly')

        # Summary statistics are sorted by effect size, so ENSG00000284662 comes first
        self.assertTrue(np.all(raw.R == np.array([35, 53])), msg='MAC values not inferred correctly')
        self.assertTrue(np.allclose(raw.beta_hat, np.array([-0.0977131, 0.415842])), msg='Effect sizes not inferred correctly')
        self.assertTrue(np.allclose(raw.se_hat, np.array([0.340252, 0.21779])), msg='Standard errors not inferred correctly')

        self.assertIsNone(raw.A, msg='A should be None when A1FREQ_CASES and N_CASES are absent')

        # Only a handful of markers look Firth-corrected, so no reversion is applied
        self.assertTrue(np.allclose(raw.beta_hat, corrected.beta_hat), msg='Effect sizes should not be reverted')
        self.assertTrue(np.allclose(raw.se_hat, corrected.se_hat), msg='Standard errors should not be reverted')

    def test_from_regenie_output_ignoring_chisq(self):

        # Without CHISQ there is no Wald discrepancy to compare against, so Firth markers
        # are flagged by p-value instead. The threshold here admits the two markers at
        # m = 0.056, of which one survives the mask
        raw, corrected = ScoreSumStats.from_regenie_output(
            self.regenie_file, mask='M2.0.01', firth=True, ignore_chisq=True,
            firth_p_thresh=0.1, verbose=False
        )

        self.assertEqual(raw.m, 2, msg='Mask not applied correctly')
        self.assertEqual(int(raw.firth.sum()), 1, msg='The p-value fallback flagged the wrong number of markers')

        # Summary statistics are sorted by effect size, so the flagged marker is second
        self.assertTrue(np.array_equal(raw.firth, np.array([False, True])), msg='The p-value fallback flagged the wrong marker')

        self.assertTrue(np.allclose(raw.beta_hat[0], corrected.beta_hat[0]), msg='An unflagged marker should not be reverted')
        self.assertFalse(np.allclose(raw.beta_hat[1], corrected.beta_hat[1]), msg='The flagged marker should be reverted')

    def test_from_regenie_output_ignoring_chisq_without_firth(self):

        # Neither detection route is available, so nothing is flagged and the two outputs
        # are the same object
        raw, corrected = ScoreSumStats.from_regenie_output(
            self.regenie_file, mask='M2.0.01', firth=False, ignore_chisq=True, verbose=False
        )

        self.assertIs(raw, corrected, msg='Raw and corrected outputs should be the same object with no Firth detection')
        self.assertIsNone(raw.firth, msg='No marker should be flagged without a detection route')

    def test_from_regenie_output_no_mask(self):

        raw, _ = ScoreSumStats.from_regenie_output(self.regenie_file, verbose=False)

        self.assertEqual(raw.m, 9, msg='All markers should be retained without a mask')
        self.assertEqual(raw.n, 468988, msg='Number of individuals not inferred correctly')


    @staticmethod
    def write_regenie_file(directory, rows):

        # Builds a `regenie` file from (ID, A1FREQ, BETA, SE, CHISQ, LOG10P) tuples
        path = Path(directory) / 'synthetic.regenie'
        header = REGENIE_OUTPUT.strip().split('\n')[0]
        lines = [
            f'1 68502 {marker} ref M1.0.01 {a1freq} 468988 ADD {beta} {se} {chisq} {log10p} NA'
            for marker, a1freq, beta, se, chisq, log10p in rows
        ]
        path.write_text('\n'.join([header] + lines) + '\n')

        return path

    def test_from_regenie_output_chisq_flags_discrepant_markers(self):

        # The Wald statistic is (BETA / SE)^2. A CHISQ that disagrees with it comes from the
        # penalized likelihood ratio test, so the marker was Firth-corrected
        with tempfile.TemporaryDirectory() as tmp:

            path = self.write_regenie_file(tmp, [
                ('CLEAN', 5.65046e-05, 0.415842, 0.21779, 3.64571, 1.25016),
                ('FIRTH', 5.65046e-05, 0.415842, 0.21779, 5.00000, 1.25016)
            ])

            raw, corrected = ScoreSumStats.from_regenie_output(path, firth=True, verbose=False)

            df = raw.df.set_index('marker')

            self.assertFalse(bool(df.firth['CLEAN']), msg='A marker whose CHISQ matches the Wald statistic was flagged')
            self.assertTrue(bool(df.firth['FIRTH']), msg='A marker whose CHISQ disagrees with the Wald statistic was not flagged')

            corrected_df = corrected.df.set_index('marker')

            self.assertAlmostEqual(float(corrected_df.beta_hat['CLEAN']), float(df.beta_hat['CLEAN']), places=5, msg='An unflagged marker was reverted')
            self.assertNotAlmostEqual(float(corrected_df.beta_hat['FIRTH']), float(df.beta_hat['FIRTH']), places=5, msg='The flagged marker was not reverted')

    def test_from_regenie_output_chisq_tolerance(self):

        # Detection is a comparison against an absolute tolerance of 1e-4, so a discrepancy
        # below it is rounding in the reported CHISQ rather than Firth correction
        with tempfile.TemporaryDirectory() as tmp:

            wald = (0.415842 / 0.21779)**2

            path = self.write_regenie_file(tmp, [
                ('BELOW', 5.65046e-05, 0.415842, 0.21779, wald + 9e-05, 1.25016),
                ('ABOVE', 5.65046e-05, 0.415842, 0.21779, wald + 2e-04, 1.25016)
            ])

            raw, _ = ScoreSumStats.from_regenie_output(path, firth=True, verbose=False)

            df = raw.df.set_index('marker')

            self.assertFalse(bool(df.firth['BELOW']), msg='A discrepancy within the tolerance was flagged')
            self.assertTrue(bool(df.firth['ABOVE']), msg='A discrepancy beyond the tolerance was not flagged')

    def test_from_regenie_output_chisq_noise_rule(self):

        # Without firth=True, a handful of discrepant markers is taken to be numerical noise.
        # More than 100 of them is taken to be real Firth correction
        with tempfile.TemporaryDirectory() as tmp:

            def rows(count):
                return [(f'MARKER{j}', 5.65046e-05, 0.415842, 0.21779, 5.0, 1.25016) for j in range(count)]

            at_threshold = self.write_regenie_file(tmp, rows(100))
            raw, corrected = ScoreSumStats.from_regenie_output(at_threshold, firth=False, verbose=False)

            self.assertIsNone(raw.firth, msg='100 discrepant markers should be dismissed as noise')
            self.assertIs(raw, corrected, msg='Nothing should be reverted when the discrepancies are dismissed')

            over_threshold = self.write_regenie_file(tmp, rows(101))
            raw, corrected = ScoreSumStats.from_regenie_output(over_threshold, firth=False, verbose=False)

            self.assertIsNotNone(raw.firth, msg='More than 100 discrepant markers should be kept')
            self.assertEqual(int(raw.firth.sum()), 101, msg='Every discrepant marker should be flagged')
            self.assertIsNot(raw, corrected, msg='The kept markers should be reverted')

    def test_from_regenie_output_chisq_noise_rule_ignored_when_firth_expected(self):

        # firth=True says the correction was applied, so even a single discrepant marker is kept
        with tempfile.TemporaryDirectory() as tmp:

            path = self.write_regenie_file(tmp, [
                ('CLEAN', 5.65046e-05, 0.415842, 0.21779, 3.64571, 1.25016),
                ('FIRTH', 5.65046e-05, 0.415842, 0.21779, 5.00000, 1.25016)
            ])

            raw, _ = ScoreSumStats.from_regenie_output(path, firth=True, verbose=False)

            self.assertIsNotNone(raw.firth, msg='The noise rule should not apply when Firth correction is expected')
            self.assertEqual(int(raw.firth.sum()), 1, msg='The single discrepant marker should be flagged')

    def test_from_regenie_output_p_value_fallback_boundary(self):

        # The fallback compares LOG10P against -log10(threshold), so a marker exactly at the
        # threshold is not flagged
        with tempfile.TemporaryDirectory() as tmp:

            path = self.write_regenie_file(tmp, [
                ('AT', 5.65046e-05, 0.415842, 0.21779, 3.64571, 1.0),
                ('BELOW', 5.65046e-05, 0.415842, 0.21779, 3.64571, 1.5)
            ])

            raw, _ = ScoreSumStats.from_regenie_output(
                path, firth=True, ignore_chisq=True, firth_p_thresh=0.1, verbose=False
            )

            df = raw.df.set_index('marker')

            self.assertFalse(bool(df.firth['AT']), msg='A marker exactly at the p-value threshold was flagged')
            self.assertTrue(bool(df.firth['BELOW']), msg='A marker below the p-value threshold was not flagged')

    def test_from_regenie_output_infers_a_from_case_columns(self):

        # With --af-cc, the case allele count is 2 * A1FREQ_CASES * N_CASES
        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / 'af_cc.regenie'
            header, *lines = REGENIE_OUTPUT.strip().split('\n')
            path.write_text('\n'.join(
                [f'{header} A1FREQ_CASES N_CASES'] + [f'{line} 0.001 20000' for line in lines]
            ) + '\n')

            raw, _ = ScoreSumStats.from_regenie_output(path, mask='M2.0.01', verbose=False)

            self.assertIsNotNone(raw.A, msg='A should be inferred when A1FREQ_CASES and N_CASES are present')
            self.assertTrue((raw.A == 40).all(), msg='A not inferred from the case allele frequency and case count')
    def test_from_backman_output(self):

        raw, _ = ScoreSumStats.from_backman_output(self.backman_file, n=self.backman_n, mask='M1.001', p_thresh=0.05, verbose=False)

        self.assertEqual(raw.m, 3, msg='Mask not applied correctly')
        self.assertEqual(raw.n, self.backman_n, msg='Number of individuals not set correctly')

        df = raw.df.set_index('marker')

        self.assertAlmostEqual(float(df.beta_hat[SAMD11]), np.log(0.795068), places=5, msg='Effect sizes not converted from odds ratios')
        self.assertAlmostEqual(float(df.beta_hat[NOC2L]), np.log(1.24531), places=5, msg='Effect sizes not converted from odds ratios')
        self.assertAlmostEqual(float(df.beta_hat[PERM1]), np.log(2.31044), places=5, msg='Effect sizes not converted from odds ratios')

        self.assertAlmostEqual(float(df.se_hat[SAMD11]), 0.158955, places=5, msg='Standard errors not set correctly')
        self.assertAlmostEqual(float(df.se_hat[NOC2L]), 0.121004, places=5, msg='Standard errors not set correctly')
        self.assertAlmostEqual(float(df.se_hat[PERM1]), 0.291447, places=5, msg='Standard errors not set correctly')

        # R = 2 * n * effect_allele_frequency
        self.assertEqual(int(df.R[SAMD11]), 730, msg='MAC values not inferred correctly')
        self.assertEqual(int(df.R[NOC2L]), 1084, msg='MAC values not inferred correctly')
        self.assertEqual(int(df.R[PERM1]), 405, msg='MAC values not inferred correctly')

        # Only PERM1 falls below the p-value threshold, so only it is flagged as Firth-corrected
        self.assertFalse(bool(df.firth[SAMD11]), msg='Firth mask not inferred from the p-values')
        self.assertFalse(bool(df.firth[NOC2L]), msg='Firth mask not inferred from the p-values')
        self.assertTrue(bool(df.firth[PERM1]), msg='Firth mask not inferred from the p-values')

    def test_from_backman_output_reverts_only_significant_markers(self):

        raw, corrected = ScoreSumStats.from_backman_output(self.backman_file, n=self.backman_n, mask='M1.001', p_thresh=0.05, verbose=False)

        raw_df = raw.df.set_index('marker')
        corrected_df = corrected.df.set_index('marker')

        # SAMD11 and NOC2L are above the threshold, so their statistics are passed through
        for m in [SAMD11, NOC2L]:
            self.assertAlmostEqual(float(corrected_df.beta_hat[m]), float(raw_df.beta_hat[m]), places=5, msg='Effect sizes of markers above the threshold were changed')
            self.assertAlmostEqual(float(corrected_df.se_hat[m]), float(raw_df.se_hat[m]), places=5, msg='Standard errors of markers above the threshold were changed')

        self.assertNotAlmostEqual(float(corrected_df.beta_hat[PERM1]), float(raw_df.beta_hat[PERM1]), places=5, msg='Effect size of the Firth-corrected marker was not reverted')

    def test_from_backman_output_no_mask(self):

        raw, _ = ScoreSumStats.from_backman_output(self.backman_file, n=self.backman_n, verbose=False)

        self.assertEqual(raw.m, 9, msg='All markers should be retained without a mask')


    def test_from_backman_output_p_value_boundary(self):

        # Detection is a strict comparison, so a marker exactly at the threshold is not flagged
        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / 'backman.tsv'
            path.write_text(BACKMAN_OUTPUT.replace('\t0.003821\t', '\t0.05\t'))

            raw, _ = ScoreSumStats.from_backman_output(
                path, n=self.backman_n, mask='M1.001', p_thresh=0.05, verbose=False
            )

            df = raw.df.set_index('marker')

            self.assertFalse(bool(df.firth[PERM1]), msg='A marker exactly at the p-value threshold was flagged')
            self.assertEqual(int(df.firth.sum()), 0, msg='No marker should be flagged at the threshold')
    def test_revert_firth_no_firth_markers(self):

        raw, corrected = ScoreSumStats.revert_firth(
            self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, self.n, verbose=False
        )

        self.assertIs(raw, corrected, msg='Raw and corrected outputs should be the same object without Firth markers')

        _, corrected = ScoreSumStats.revert_firth(
            self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, self.n,
            possibly_firth=np.zeros(self.m, dtype=bool), verbose=False
        )

        self.assertTrue(np.allclose(corrected.beta_hat, np.sort(self.beta_hat)), msg='Effect sizes should not be reverted when the Firth mask is empty')

    def test_revert_firth_with_known_a(self):

        # Build markers whose score test statistics are known, then form the Firth
        # estimates `regenie` would report for them and check that they are recovered
        R = np.array([10, 20, 40, 60])
        A = np.array([4, 3, 25, 30])
        p_null = np.array([0.1, 0.2, 0.5, 0.4])

        fisher_info = R * p_null * (1 - p_null)
        beta_score = (A - R * p_null) / fisher_info
        se_score = 1 / np.sqrt(fisher_info)

        p_b = (A + 0.5) / (R + 1)
        log_or_firth = np.log(p_b / (1 - p_b)) - np.log(p_null / (1 - p_null))
        se_firth = 1 / np.sqrt(R * p_b * (1 - p_b))

        marker = np.array([f'GENE{j}' for j in range(len(R))])
        chrom = np.array([str(1 + j % 22) for j in range(len(R))])
        firth = np.ones(len(R), dtype=bool)

        raw, corrected = ScoreSumStats.revert_firth(
            marker, chrom, log_or_firth, se_firth, R, self.n, A=A, possibly_firth=firth, verbose=False
        )

        raw_df = raw.df.set_index('marker')
        corrected_df = corrected.df.set_index('marker')

        for j, m in enumerate(marker):
            self.assertAlmostEqual(float(raw_df.beta_hat[m]), log_or_firth[j], places=5, msg='Raw effect sizes should be left untouched')
            self.assertAlmostEqual(float(corrected_df.beta_hat[m]), beta_score[j], places=4, msg='Reverted effect size incorrect')
            self.assertAlmostEqual(float(corrected_df.se_hat[m]), se_score[j], places=4, msg='Reverted standard error incorrect')

    def test_revert_firth_without_known_a(self):

        # Same setup, but A is unknown and has to be recovered from the reported SE.
        # The two roots are only told apart by the sign of the score, which is reliable
        # in the rare variant regime where p_b < 0.5, so A stays well below R / 2
        R = np.array([10, 20, 40, 60])
        A = np.array([1, 2, 5, 6])
        p_null = np.array([0.05, 0.08, 0.1, 0.07])

        fisher_info = R * p_null * (1 - p_null)
        beta_score = (A - R * p_null) / fisher_info
        se_score = 1 / np.sqrt(fisher_info)

        p_b = (A + 0.5) / (R + 1)
        log_or_firth = np.log(p_b / (1 - p_b)) - np.log(p_null / (1 - p_null))
        se_firth = 1 / np.sqrt(R * p_b * (1 - p_b))

        marker = np.array([f'GENE{j}' for j in range(len(R))])
        chrom = np.array([str(1 + j % 22) for j in range(len(R))])
        firth = np.ones(len(R), dtype=bool)

        _, corrected = ScoreSumStats.revert_firth(
            marker, chrom, log_or_firth, se_firth, R, self.n, A=None, possibly_firth=firth, verbose=False
        )

        corrected_df = corrected.df.set_index('marker')

        self.assertIsNone(corrected.A, msg='A should remain None when it is not supplied')

        for j, m in enumerate(marker):
            self.assertAlmostEqual(float(corrected_df.beta_hat[m]), beta_score[j], places=4, msg='Reverted effect size incorrect without a known A')
            self.assertAlmostEqual(float(corrected_df.se_hat[m]), se_score[j], places=4, msg='Reverted standard error incorrect without a known A')

    def test_revert_firth_leaves_uncorrected_markers_alone(self):

        firth = np.zeros(self.m, dtype=bool)
        firth[:5] = True

        _, corrected = ScoreSumStats.revert_firth(
            self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, self.n, A=self.A, possibly_firth=firth, verbose=False
        )

        df = corrected.df.set_index('marker')

        for m, beta_hat, se_hat in zip(self.marker[~firth], self.beta_hat[~firth], self.se_hat[~firth]):
            self.assertAlmostEqual(float(df.beta_hat[m]), beta_hat, places=5, msg='Effect sizes of uncorrected markers were changed')
            self.assertAlmostEqual(float(df.se_hat[m]), se_hat, places=5, msg='Standard errors of uncorrected markers were changed')

    @classmethod
    def tearDownClass(cls):

        # Remove simulated summary statistics from disk
        if os.path.isdir(cls.output_dir):
            shutil.rmtree(cls.output_dir)


if __name__ == '__main__':

    unittest.main()


class TestNormalizeChrom(unittest.TestCase):

    def test_autosomes(self):

        self.assertListEqual(list(_normalize_chrom([1, '2', 22, '22'])), ['1', '2', '22', '22'])

    def test_the_sex_chromosome_codings(self):

        # Either coding of the X chromosome, in either case, with or without the prefix
        self.assertListEqual(list(_normalize_chrom([23, '23', 'X', 'x', 'chrX', 'CHR23'])), ['X'] * 6)

    def test_the_chr_prefix(self):

        self.assertListEqual(list(_normalize_chrom(['chr1', 'Chr7'])), ['1', '7'])

    def test_float_codings(self):

        # A chromosome column read alongside missing values comes back as floats
        self.assertListEqual(list(_normalize_chrom(np.array([1.0, 23.0]))), ['1', 'X'])

    def test_returns_strings(self):

        self.assertEqual(_normalize_chrom([1]).dtype.kind, 'U', msg='Chromosomes should be strings')

    def test_unsupported_chromosomes(self):

        # Unsupported chromosomes come back marked rather than raising, so that the caller
        # can drop those markers instead of having to filter the input first
        unsupported = ['Y', 24, 'MT', 'chrM', '0', '', 'nonsense']

        self.assertListEqual(
            list(_normalize_chrom(unsupported)), [UNSUPPORTED_CHROMOSOME] * len(unsupported),
            msg='A chromosome the package does not support should be marked as unsupported'
        )

    def test_supported_chromosomes_are_not_marked(self):

        self.assertNotIn(
            UNSUPPORTED_CHROMOSOME, list(_normalize_chrom([1, 22, 'X', 23])),
            msg='A supported chromosome was marked as unsupported'
        )


class TestScoreSumStatsChrom(unittest.TestCase):

    def setUp(self):

        self.marker = np.array(['SNP01', 'SNP02', 'SNP03'])
        self.beta_hat = np.array([0.5, -0.8, 0.1])
        self.se_hat = np.array([1.5, 1.3, 1.1])
        self.R = np.array([5, 9, 12])
        self.chrom = np.array([1, 23, 'X'], dtype=object)

    def build(self, chrom=None, **kwargs):

        chrom = self.chrom if chrom is None else chrom

        return ScoreSumStats(self.marker, chrom, self.beta_hat, self.se_hat, self.R, n=10_000, **kwargs)

    def test_chrom_is_required(self):

        # Getting the chromosomes wrong silently is worse than having to supply them, so
        # there is no default
        with self.assertRaises(TypeError, msg='The chromosomes should be a required argument'):
            ScoreSumStats(
                self.marker, beta_hat=self.beta_hat, se_hat=self.se_hat, R=self.R, n=10_000
            )

    def test_chrom_is_standardized_and_sorted(self):

        sum_stats = self.build(chrom=self.chrom)

        # The markers are re-sorted by effect size, so the chromosomes have to travel with them
        by_marker = dict(zip(sum_stats.marker, sum_stats.chrom))

        self.assertDictEqual(by_marker, {'SNP01': '1', 'SNP02': 'X', 'SNP03': 'X'})

    def test_chrom_in_the_data_frame(self):

        df = self.build(chrom=self.chrom).df

        self.assertIn('chrom', df.columns, msg='The chromosome is missing from the data frame')
        self.assertDictEqual(dict(zip(df.marker, df.chrom)), {'SNP01': '1', 'SNP02': 'X', 'SNP03': 'X'})

    def test_chrom_survives_sampling(self):

        sum_stats = self.build(chrom=self.chrom)
        sample = sum_stats.sample(jax.random.PRNGKey(0), 2)

        by_marker = dict(zip(sum_stats.marker, sum_stats.chrom))

        self.assertDictEqual(dict(zip(sample.marker, sample.chrom)), {m: by_marker[m] for m in sample.marker})

    def test_unsupported_chromosomes_are_dropped(self):

        # The Y chromosome and the mitochondrial genome are not chromosomes the likelihood
        # is defined for, so those markers are dropped rather than rejected
        sum_stats = ScoreSumStats(
            np.array(['SNP01', 'SNP02', 'SNP03']), np.array(['1', 'Y', 'MT'], dtype=object),
            self.beta_hat, self.se_hat, self.R, n=10_000,
            A=np.array([1.0, 2.0, 3.0]), eta_bar_hat=np.array([0.1, 0.2, 0.3]),
            firth=np.array([True, False, True]), verbose=False
        )

        self.assertEqual(sum_stats.m, 1, msg='The unsupported markers were not dropped')
        self.assertListEqual(list(sum_stats.marker), ['SNP01'], msg='The wrong marker was kept')
        self.assertListEqual(list(sum_stats.chrom), ['1'], msg='The wrong chromosome was kept')

        # Every array has to be cut the same way, or the columns stop lining up
        self.assertEqual(float(sum_stats.beta_hat[0]), self.beta_hat[0], msg='The effect sizes were not filtered alongside')
        self.assertEqual(float(sum_stats.se_hat[0]), self.se_hat[0], msg='The standard errors were not filtered alongside')
        self.assertEqual(int(sum_stats.R[0]), self.R[0], msg='The MAC values were not filtered alongside')
        self.assertEqual(float(sum_stats.A[0]), 1.0, msg='A was not filtered alongside')
        self.assertAlmostEqual(float(sum_stats.eta_bar_hat[0]), 0.1, places=6, msg='The mean covariate values were not filtered alongside')
        self.assertEqual(bool(sum_stats.firth[0]), True, msg='The Firth mask was not filtered alongside')

    def test_every_marker_dropped(self):

        # Dropping every marker means the column was not a chromosome column, which is
        # worth saying rather than leaving an empty object to fail downstream
        with self.assertRaises(ValueError, msg='An empty result should raise'):
            ScoreSumStats(
                self.marker, np.array(['ref', 'ref', 'ref'], dtype=object),
                self.beta_hat, self.se_hat, self.R, n=10_000, verbose=False
            )

    def test_dropped_markers_are_reported(self):

        with contextlib.redirect_stdout(io.StringIO()) as out:
            ScoreSumStats(
                self.marker, np.array(['1', 'Y', 'MT'], dtype=object),
                self.beta_hat, self.se_hat, self.R, n=10_000, verbose=True
            )

        message = out.getvalue()

        self.assertIn('2 of 3 markers', message, msg='The number of dropped markers was not reported')
        self.assertIn('Y: 1', message, msg='The message does not say which chromosomes went')
        self.assertIn('MT: 1', message, msg='The message does not say which chromosomes went')

    def test_nothing_is_reported_when_every_chromosome_is_supported(self):

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.build(chrom=self.chrom)

        self.assertEqual(out.getvalue(), '', msg='Nothing should be reported when no marker is dropped')

    def test_dropped_markers_can_be_silenced(self):

        with contextlib.redirect_stdout(io.StringIO()) as out:
            ScoreSumStats(
                self.marker, np.array(['1', 'Y', 'MT'], dtype=object),
                self.beta_hat, self.se_hat, self.R, n=10_000, verbose=False
            )

        self.assertEqual(out.getvalue(), '', msg='The report was printed despite verbose being unset')

    def test_from_regenie_output_drops_unsupported_chromosomes(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / 'sum_stats.regenie'
            path.write_text(REGENIE_OUTPUT.replace('\n1 934249 ENSG00000187634', '\nY 934249 ENSG00000187634'))

            with contextlib.redirect_stdout(io.StringIO()) as out:
                _, sum_stats = ScoreSumStats.from_regenie_output(path, verbose=True)

        self.assertNotIn('ENSG00000187634.M1.singleton', list(sum_stats.marker), msg='The Y chromosome marker was kept')
        self.assertIn('Y: 1', out.getvalue(), msg='The dropped marker was not reported')

        # The importer builds two objects from the same markers, so the report must not be
        # made twice
        self.assertEqual(out.getvalue().count('have been dropped'), 1, msg='The report was made twice')

    def test_from_regenie_output(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / 'sum_stats.regenie'
            path.write_text(REGENIE_OUTPUT.replace('\n1 68502 ENSG00000186092.M1.0.01', '\n23 68502 ENSG00000186092.M1.0.01'))

            _, sum_stats = ScoreSumStats.from_regenie_output(path, verbose=False)

        by_marker = dict(zip(sum_stats.marker, sum_stats.chrom))

        self.assertEqual(by_marker['ENSG00000186092.M1.0.01'], 'X', msg='Chromosome 23 should be read as the X chromosome')
        self.assertEqual(by_marker['ENSG00000187634.M1.singleton'], '1', msg='The CHROM column was not read')

    def test_from_backman_output(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / 'sum_stats.tsv'
            path.write_text(BACKMAN_OUTPUT)

            _, sum_stats = ScoreSumStats.from_backman_output(path, n=450_000, mask='M1.001', verbose=False)

        self.assertListEqual(sorted(set(sum_stats.chrom)), ['1'], msg='The chromosome column was not read')


class TestFitContingencyCounts(unittest.TestCase):

    r'''The contingency counts and the mean covariate values of the carriers.

    The fixture is built backwards from a contingency table whose carriers all share the
    prevalence, so the score and the Fisher information it implies are exactly the ones
    the estimator inverts, and the counts have to come back unchanged.
    '''

    OMEGA = 0.1

    @classmethod
    def setUpClass(cls):

        cls.marker = np.array(['GENE1', 'GENE2', 'GENE3'])
        cls.chrom = np.array(['1', '2', '3'])
        cls.R = np.array([20, 30, 40])
        cls.A = np.array([4.0, 2.0, 6.0])

        S = cls.A - cls.R * cls.OMEGA
        V = cls.R * cls.OMEGA * (1 - cls.OMEGA)

        cls.se_hat = 1 / np.sqrt(V)
        cls.beta_hat = S / V

    def sum_stats(self, A=None, eta_bar_hat=None, omega_hat=OMEGA):

        sum_stats = ScoreSumStats(
            self.marker, self.chrom, self.beta_hat, self.se_hat, self.R, n=10_000,
            A=A, eta_bar_hat=eta_bar_hat
        )
        sum_stats.omega_hat = omega_hat

        return sum_stats

    def test_does_not_need_the_prevalence(self):

        # Both the reported and the estimated counts, since they take different paths
        for A in [self.A, None]:

            without = self.sum_stats(A=A, omega_hat=None)
            without.fit_contingency_counts(verbose=False)

            with_omega = self.sum_stats(A=A)
            with_omega.fit_contingency_counts(verbose=False)

            self.assertTrue(np.array_equal(np.asarray(without.A), np.asarray(with_omega.A)), msg='The prevalence changed the contingency counts')
            self.assertTrue(np.allclose(np.asarray(without.eta_bar_hat), np.asarray(with_omega.eta_bar_hat)), msg='The prevalence changed the mean covariate values')

    def test_uses_the_reported_counts(self):

        sum_stats = self.sum_stats(A=self.A)
        reported = np.asarray(sum_stats.A)

        sum_stats.fit_contingency_counts(verbose=False)

        self.assertTrue(np.array_equal(np.asarray(sum_stats.A), reported), msg='The reported counts should be used rather than estimated')

    def test_estimates_the_counts_without_reported_ones(self):

        sum_stats = self.sum_stats()

        self.assertIsNone(sum_stats.A, msg='The fixture should report no case allele counts')

        sum_stats.fit_contingency_counts(verbose=False)

        expected = np.asarray(self.sum_stats(A=self.A).A)

        self.assertTrue(np.array_equal(np.asarray(sum_stats.A), expected), msg='The estimated counts do not recover the table the fixture was built from')

    def test_force_overrides_the_reported_counts(self):

        # Forcing the estimate is how the estimator is checked against a simulation, and
        # here it has to land back on the counts that were reported
        sum_stats = self.sum_stats(A=self.A)
        sum_stats.fit_contingency_counts(force=True, verbose=False)

        expected = np.asarray(self.sum_stats(A=self.A).A)

        self.assertTrue(np.array_equal(np.asarray(sum_stats.A), expected), msg='Forcing the estimate did not recover the reported counts')

    def test_the_mean_covariate_values(self):

        sum_stats = self.sum_stats(A=self.A)
        sum_stats.fit_contingency_counts(verbose=False)

        self.assertEqual(sum_stats.eta_bar_hat.shape, (sum_stats.m,), msg='The mean covariate values have the wrong dimensions')

        # Every carrier of the fixture sits at the prevalence, so only the intercept is left
        logit_omega = np.log(self.OMEGA / (1 - self.OMEGA))
        self.assertTrue(np.allclose(np.asarray(sum_stats.eta_bar_hat), logit_omega, atol=1E-6), msg='The mean covariate values should equal the logit prevalence when every carrier sits at the prevalence')

    @staticmethod
    def information_bound(A, S, R):

        r'''The largest Fisher information carriers with these counts allow.'''

        return (A - S) * (1 - (A - S) / R)

    def test_the_estimated_counts_satisfy_the_information_bound(self):

        # Each gene's information sits between the approximations at the true count and
        # the count below it, but closer to the one below. The closest match alone picks
        # the count below, whose bound the information then exceeds
        marker = np.array(['GENE1', 'GENE2', 'GENE3'])
        R = np.array([50, 120, 300])
        A = np.array([6, 9, 25])
        S = np.array([1.5, -2.0, 4.0])

        upper = self.information_bound(A, S, R)
        lower = self.information_bound(A - 1, S, R)
        V = upper - 0.8 * (upper - lower)

        sum_stats = ScoreSumStats(marker, self.chrom, S / V, 1 / np.sqrt(V), R, n=10_000, verbose=False)
        sum_stats.fit_contingency_counts(verbose=False)

        estimated = dict(zip(sum_stats.marker, np.asarray(sum_stats.A)))

        self.assertEqual([estimated[m] for m in marker], list(A), msg='The estimated counts are not the smallest ones the information bound allows')

    def test_simulated_counts_satisfy_the_information_bound(self):

        # Carriers whose covariate values differ have less information than the bound at
        # their count, so every estimated count has to leave room for the reported one
        generator = np.random.default_rng(0)

        m = 200
        R = generator.integers(10, 500, size=m)
        A = np.empty(m)
        S = np.empty(m)
        V = np.empty(m)

        for j in range(m):
            pi = 1 / (1 + np.exp(-generator.normal(-2.5, 1.0, size=R[j])))
            A[j] = generator.binomial(1, pi).sum()
            S[j] = A[j] - pi.sum()
            V[j] = (pi * (1 - pi)).sum()

        marker = np.array([f'GENE{j:03d}' for j in range(m)])
        chrom = np.array([str(1 + j % 22) for j in range(m)])

        sum_stats = ScoreSumStats(marker, chrom, S / V, 1 / np.sqrt(V), R, n=10_000, verbose=False)
        sum_stats.fit_contingency_counts(verbose=False)

        bound = self.information_bound(np.asarray(sum_stats.A), np.asarray(sum_stats.S), np.asarray(sum_stats.R))
        n_violations = int((np.asarray(sum_stats.V) > bound * (1 + 1E-12)).sum())

        self.assertEqual(n_violations, 0, msg=f'{n_violations} of {m} estimated counts leave the reported information above its bound')

    def test_falls_back_when_no_count_satisfies_the_information_bound(self):

        # The information is above R / 4, which no count allows, as for a burden score
        # whose carriers hold more than one qualifying allele. The closest count is still
        # returned, which is the one nearest the peak on its side
        R = np.array([40])
        S = np.array([1.0])
        V = np.array([15.0])

        sum_stats = ScoreSumStats(np.array(['GENE1']), np.array(['1']), S / V, 1 / np.sqrt(V), R, n=10_000, verbose=False)
        sum_stats.fit_contingency_counts(verbose=False)

        self.assertEqual(int(sum_stats.A[0]), 20, msg='The closest count was not returned when none satisfies the bound')
        self.assertTrue(bool(np.isfinite(sum_stats.eta_bar_hat[0])), msg='The mean covariate value is not finite in the fallback')

    def test_the_batch_size_does_not_change_the_result(self):

        # The markers are estimated independently, so batching is only a matter of how
        # many are compiled at once
        one = self.sum_stats()
        one.fit_contingency_counts(batch_size=1, verbose=False)

        many = self.sum_stats()
        many.fit_contingency_counts(batch_size=100, verbose=False)

        self.assertTrue(np.array_equal(np.asarray(one.A), np.asarray(many.A)), msg='The batch size changed the estimated counts')
        self.assertTrue(np.allclose(np.asarray(one.eta_bar_hat), np.asarray(many.eta_bar_hat)), msg='The batch size changed the mean covariate values')

    def test_supplied_mean_covariate_values_are_kept(self):

        # They are a deterministic function of the counts, so recomputing them would be
        # harmless, but an object rebuilt from a finished fit should come back unchanged
        supplied = np.array([0.5, -0.25, 1.0])
        sum_stats = self.sum_stats(A=self.A, eta_bar_hat=supplied)

        sum_stats.fit_contingency_counts(verbose=False)

        map_idx = np.argsort(np.argsort(self.beta_hat))

        self.assertTrue(np.allclose(np.asarray(sum_stats.eta_bar_hat)[map_idx], supplied), msg='The supplied mean covariate values were overwritten')

    def test_force_overrides_supplied_mean_covariate_values(self):

        sum_stats = self.sum_stats(A=self.A, eta_bar_hat=np.array([0.5, -0.25, 1.0]))
        sum_stats.fit_contingency_counts(force=True, verbose=False)

        logit_omega = np.log(self.OMEGA / (1 - self.OMEGA))
        self.assertTrue(np.allclose(np.asarray(sum_stats.eta_bar_hat), logit_omega, atol=1E-6), msg='Forcing the estimate did not replace the supplied mean covariate values')

    def test_the_fit_is_carried_through_a_sample(self):

        sum_stats = self.sum_stats(A=self.A)
        sum_stats.fit_contingency_counts(verbose=False)

        sample = sum_stats.sample(jax.random.PRNGKey(0), 2)

        self.assertEqual(float(sample.omega_hat), self.OMEGA, msg='The prevalence was not carried through to the sample')
        self.assertEqual(sample.eta_bar_hat.shape, (2,), msg='The mean covariate values were not subset alongside the statistics')

        # The local parameters have to stay paired with the markers they were fit from,
        # which the constructor re-sorts
        full = sum_stats.df.set_index('marker')

        for marker, A, eta_bar_hat in zip(sample.marker, sample.A, sample.eta_bar_hat):
            self.assertAlmostEqual(float(A), float(full.A[marker]), places=6, msg='The counts are not paired with their markers after sampling')
            self.assertAlmostEqual(float(eta_bar_hat), float(full.eta_bar_hat[marker]), places=6, msg='The mean covariate values are not paired with their markers after sampling')

    def test_the_data_frame_reports_the_mean_covariate_values(self):

        sum_stats = self.sum_stats(A=self.A)

        self.assertNotIn('eta_bar_hat', sum_stats.df.columns, msg='The mean covariate values should not be reported before they are recovered')

        sum_stats.fit_contingency_counts(verbose=False)

        self.assertIn('eta_bar_hat', sum_stats.df.columns, msg='The mean covariate values are missing from the data frame')

    def test_reports_when_the_counts_are_reported(self):

        sum_stats = self.sum_stats(A=self.A)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            sum_stats.fit_contingency_counts(verbose=True)

        self.assertIn('reported contingency counts', out.getvalue(), msg='Skipping the estimation was not reported')

    def test_is_silent_when_asked(self):

        sum_stats = self.sum_stats(A=self.A)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            sum_stats.fit_contingency_counts(verbose=False)

        self.assertEqual(out.getvalue(), '', msg='Output was produced with verbose off')
