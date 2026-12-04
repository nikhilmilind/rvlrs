import os
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyplink

from rvlrs import ScoreSumStats
from rvlrs.simulation import Simulation


class TestSimulation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.n = 1000
        cls.m = 100
        cls.p = 20
        cls.omega = 0.1
        cls.min_R = 5
        cls.max_R = 5
        cls.beta_mean = -0.1
        cls.beta_sd = 0.01
        cls.lambd_sd = 0.1
        cls.seed = 42
        cls.output_prefix = Path('data/test/test_simulation')
        cls.simulation = Simulation(
            cls.n, cls.m, cls.p, cls.omega, min_R=cls.min_R, max_R=cls.max_R,
            beta_mean=cls.beta_mean, beta_sd=cls.beta_sd, lambd_sd=cls.lambd_sd, seed=cls.seed
        )

        # A separate prefix for the liability threshold model, so that the files it writes
        # do not overwrite the ones the logistic tests rely on
        cls.liability_prefix = cls.output_prefix.with_name('test_liability')

    def test_init(self):

        self.assertEqual(self.simulation.n, self.n, msg='Number of individuals not set correctly')
        self.assertEqual(self.simulation.m, self.m, msg='Number of sites not set correctly')
        self.assertEqual(self.simulation.p, self.p, msg='Number of covariates not set correctly')
        self.assertAlmostEqual(self.simulation.omega, self.omega, msg='Prevalence not set correctly')
        self.assertEqual(self.simulation.min_R, self.min_R, msg='Minimum MAC not set correctly')
        self.assertEqual(self.simulation.max_R, self.max_R, msg='Maximum MAC not set correctly')
        self.assertAlmostEqual(self.simulation.beta_mean, self.beta_mean, msg='Mean effect size not set correctly')
        self.assertAlmostEqual(self.simulation.beta_sd, self.beta_sd, msg='Effect size standard deviation not set correctly')
        self.assertAlmostEqual(self.simulation.lambd_sd, self.lambd_sd, msg='Covariate effect standard deviation not set correctly')
        self.assertIsInstance(self.simulation.generator, np.random.Generator)

        self.assertEqual(self.simulation.beta.shape, (self.m,), msg='Effect sizes have the wrong dimensions')
        self.assertEqual(self.simulation.lambd.shape, (self.p,), msg='Covariate effect sizes have the wrong dimensions')
        self.assertEqual(self.simulation.X.shape, (self.n, self.p), msg='Covariates have the wrong dimensions')
        self.assertEqual(self.simulation.G.shape, (self.n, self.m), msg='Genotypes have the wrong dimensions')

    def test_init_max_R_defaults_to_one_percent_maf(self):

        simulation = Simulation(self.n, self.m, self.p, self.omega, seed=self.seed)

        self.assertEqual(simulation.max_R, int(np.floor(0.01 * 2 * self.n)), msg='Maximum MAC not inferred from 1% MAF')

    def test_init_custom_effects(self):

        beta = np.full(self.m, -0.5)
        lambd = np.full(self.p, 0.2)

        simulation = Simulation(self.n, self.m, self.p, self.omega, beta=beta, lambd=lambd, seed=self.seed)

        self.assertTrue(np.allclose(simulation.beta, beta), msg='Supplied effect sizes were not used')
        self.assertTrue(np.allclose(simulation.lambd, lambd), msg='Supplied covariate effect sizes were not used')

    def test_init_is_reproducible(self):

        first = Simulation(self.n, self.m, self.p, self.omega, max_R=self.max_R, seed=7)
        second = Simulation(self.n, self.m, self.p, self.omega, max_R=self.max_R, seed=7)

        self.assertTrue((first.G.todense() == second.G.todense()).all(), msg='Genotypes are not reproducible from a seed')
        self.assertTrue(np.allclose(first.X, second.X), msg='Covariates are not reproducible from a seed')
        self.assertTrue(np.allclose(first.beta, second.beta), msg='Effect sizes are not reproducible from a seed')
        self.assertTrue(np.allclose(first.lambd, second.lambd), msg='Covariate effect sizes are not reproducible from a seed')
        self.assertTrue((first.ac == second.ac).all(), msg='Allele counts are not reproducible from a seed')

    def test_init_genotypes(self):

        genotypes = np.asarray(self.simulation.G.todense())

        self.assertTrue((self.simulation.ac >= self.min_R).all(), msg='Allele counts fall below the minimum MAC')
        self.assertTrue((self.simulation.ac <= self.max_R).all(), msg='Allele counts exceed the maximum MAC')

        # Each site carries exactly its allele count, and every carrier is a heterozygote
        self.assertTrue((genotypes.sum(axis=0) == self.simulation.ac).all(), msg='Genotypes do not realize the simulated allele counts')
        self.assertTrue(np.isin(genotypes, [0, 1]).all(), msg='Genotypes should only contain reference and heterozygous calls')

    def test_simulate(self):

        self.simulation.simulate(self.output_prefix, verbose=False)

        # Check BED file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.bed')), msg='BED file not generated')
        with pyplink.PyPlink(self.output_prefix, 'r') as bed:
            self.assertEqual(bed.get_nb_samples(), self.n)
            self.assertEqual(bed.get_nb_markers(), self.m)
            genotypes = np.vstack([marker_geno for _, marker_geno in bed.iter_geno()]).T
            self.assertTrue((genotypes.sum(axis=0) == self.simulation.ac).all(), msg='Allele counts not accurate')
            self.assertTrue((genotypes == self.simulation.G.todense()).all(), msg='Genotypes not accurate')

        # Check BIM file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.bim')), msg='BIM file not generated')
        with open(self.output_prefix.with_suffix('.bim'), 'r') as file:
            line_count = sum(1 for _ in file)
            self.assertEqual(line_count, self.m, msg='BIM file contains the wrong number of sites')

        # Check FAM file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.fam')), msg='FAM file not generated')
        with open(self.output_prefix.with_suffix('.fam'), 'r') as file:
            line_count = sum(1 for _ in file)
            self.assertEqual(line_count, self.n, msg='FAM file contains the wrong number of individuals')

        # Check PHENO file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.pheno')), msg='PHENO file not generated')

        pheno_file = pd.read_table(self.output_prefix.with_suffix('.pheno'), header=None, sep=' ')
        self.assertTrue((pheno_file.iloc[:, 2] == np.squeeze(self.simulation.Y + 1)).all(), msg='PHENO file has the incorrect phenotype')

        # Check COVAR file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.covar')), msg='COVAR file not generated')
        with open(self.output_prefix.with_suffix('.covar'), 'r') as file:
            line_count = sum(1 for _ in file)
            self.assertEqual(line_count, self.n, msg='COVAR file contains the wrong number of individuals')

        covar_file = pd.read_table(self.output_prefix.with_suffix('.covar'), header=None, sep=' ')
        self.assertTrue(np.allclose(covar_file.iloc[:, 2:self.p+2], self.simulation.X), msg='COVAR file has incorrect covariates')

    def test_simulate_effect_files(self):

        self.simulation.simulate(self.output_prefix, verbose=False)

        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.effects')), msg='Effects file not generated')
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.covar_effects')), msg='Covariate effects file not generated')

        effects = pd.read_table(self.output_prefix.with_suffix('.effects'))
        covar_effects = pd.read_table(self.output_prefix.with_suffix('.covar_effects'))

        self.assertListEqual(list(effects.columns), ['marker', 'beta'], msg='Effects file has the wrong columns')
        self.assertListEqual(list(covar_effects.columns), ['covar', 'lambda'], msg='Covariate effects file has the wrong columns')

        self.assertEqual(len(effects), self.m, msg='Effects file contains the wrong number of sites')
        self.assertEqual(len(covar_effects), self.p, msg='Covariate effects file contains the wrong number of covariates')

        self.assertTrue(np.allclose(effects.beta, self.simulation.beta), msg='Effects file has the wrong effect sizes')
        self.assertTrue(np.allclose(covar_effects['lambda'], self.simulation.lambd), msg='Covariate effects file has the wrong effect sizes')

        # The marker names have to match the ones written to the BIM file
        bim = pd.read_table(self.output_prefix.with_suffix('.bim'), header=None)
        self.assertListEqual(effects.marker.tolist(), bim.iloc[:, 1].tolist(), msg='Effects file marker names do not match the BIM file')

    def test_simulate_prevalence(self):

        self.simulation.simulate(self.output_prefix, verbose=False)

        # The intercept is solved for so the mean case probability is omega, but the
        # phenotype is then a Bernoulli draw, so the realized rate only approaches it
        self.assertAlmostEqual(self.simulation.Y.mean(), self.omega, delta=0.05, msg='Realized prevalence is far from the requested prevalence')

    def test_simulate_regenie_format(self):

        self.simulation.simulate(self.output_prefix, regenie=True, verbose=False)

        pheno = pd.read_table(self.output_prefix.with_suffix('.pheno'), sep=' ')
        covar = pd.read_table(self.output_prefix.with_suffix('.covar'), sep=' ')

        self.assertListEqual(list(pheno.columns), ['FID', 'IID', 'PHENO1'], msg='`regenie` phenotype file has the wrong header')
        self.assertListEqual(list(covar.columns), ['FID', 'IID'] + [f'COV{i+1}' for i in range(self.p)], msg='`regenie` covariate file has the wrong header')

        # `regenie` codes controls as zero, whereas `plink` expects one
        self.assertTrue(np.isin(pheno.PHENO1, [0, 1]).all(), msg='`regenie` phenotype file should code controls as zero')
        self.assertTrue((pheno.PHENO1 == np.squeeze(self.simulation.Y)).all(), msg='`regenie` phenotype file has the incorrect phenotype')

    def test_simulate_multiple_phenotypes(self):

        n_pheno = 3
        self.simulation.simulate(self.output_prefix, n_pheno=n_pheno, regenie=True, verbose=False)

        self.assertEqual(self.simulation.Y.shape, (self.n, n_pheno), msg='Phenotypes have the wrong dimensions')

        pheno = pd.read_table(self.output_prefix.with_suffix('.pheno'), sep=' ')

        self.assertListEqual(list(pheno.columns), ['FID', 'IID', 'PHENO1', 'PHENO2', 'PHENO3'], msg='Phenotype file has the wrong header')
        self.assertTrue((pheno.iloc[:, 2:].values == self.simulation.Y).all(), msg='Phenotype file has the incorrect phenotypes')

    def test_simulate_liability_threshold(self):

        self.simulation.simulate_liability_threshold(self.liability_prefix, verbose=False)

        for suffix in ['.bed', '.bim', '.fam', '.pheno', '.covar', '.effects', '.covar_effects']:
            self.assertTrue(os.path.isfile(self.liability_prefix.with_suffix(suffix)), msg=f'{suffix} file not generated')

        self.assertEqual(self.simulation.Y_star.shape, (self.n, 1), msg='Liabilities have the wrong dimensions')
        self.assertEqual(self.simulation.Y.shape, (self.n, 1), msg='Phenotypes have the wrong dimensions')

        # The liability is scaled to unit variance, and thresholding it at the (1 - omega)
        # quantile reproduces the requested prevalence exactly
        self.assertAlmostEqual(float(np.var(self.simulation.Y_star)), 1.0, delta=0.1, msg='Liability does not have unit variance')
        self.assertAlmostEqual(self.simulation.Y.mean(), self.omega, delta=1 / self.n, msg='Liability threshold model does not reproduce the requested prevalence')

        # Cases are exactly the individuals whose liability clears the threshold
        threshold = self.simulation.Y_star[self.simulation.Y == 1].min()
        self.assertTrue((self.simulation.Y_star[self.simulation.Y == 0] < threshold).all(), msg='Phenotype is not a threshold of the liability')

    def test_simulate_liability_threshold_rejects_large_effects(self):

        simulation = Simulation(
            self.n, self.m, self.p, self.omega, max_R=self.max_R,
            beta=np.full(self.m, -3.0), lambd=np.full(self.p, 1.5), seed=self.seed
        )

        with self.assertRaises(RuntimeError, msg='A liability with no room for the residual should raise'):
            simulation.simulate_liability_threshold(self.liability_prefix, verbose=False)

    def test_simulate_regenie(self):

        self.simulation.simulate(self.output_prefix, n_pheno=2, regenie=True, verbose=False)
        self.simulation.simulate_regenie(
            self.output_prefix, self.output_prefix,
            self.output_prefix.with_suffix('.pheno'),
            self.output_prefix.with_suffix('.covar'),
            verbose=False
        )

        # One output file per phenotype
        for i in range(2):
            self.assertTrue(os.path.isfile(self.output_prefix.with_suffix(f'.pheno{i+1}.regenie.gz')), msg='Summary statistics not generated for every phenotype')

        sum_stats = pd.read_table(self.output_prefix.with_suffix('.pheno1.regenie.gz'), sep=' ')

        self.assertListEqual(list(sum_stats.columns), [
            'CHROM', 'GENPOS', 'ID', 'ALLELE0', 'ALLELE1',
            'A1FREQ', 'A1FREQ_CASES', 'A1FREQ_CONTROLS',
            'N', 'N_CASES', 'N_CONTROLS',
            'TEST', 'BETA', 'SE', 'CHISQ', 'LOG10P', 'EXTRA'
        ], msg='Summary statistics do not have the columns `regenie` reports')

        self.assertEqual(len(sum_stats), self.m, msg='Summary statistics contain the wrong number of sites')
        self.assertTrue((sum_stats.N == self.n).all(), msg='Number of individuals not reported correctly')
        self.assertTrue((sum_stats.N_CASES + sum_stats.N_CONTROLS == self.n).all(), msg='Case and control counts do not sum to the sample size')

        # No Firth correction is applied, so the reported chi-square is the Wald statistic
        self.assertTrue(np.allclose(sum_stats.CHISQ, (sum_stats.BETA / sum_stats.SE)**2), msg='Reported chi-square is not the Wald statistic')

    def test_simulate_regenie_round_trips_through_sum_stats(self):

        self.simulation.simulate(self.output_prefix, regenie=True, verbose=False)
        self.simulation.simulate_regenie(
            self.output_prefix, self.output_prefix,
            self.output_prefix.with_suffix('.pheno'),
            self.output_prefix.with_suffix('.covar'),
            verbose=False
        )

        raw, _ = ScoreSumStats.from_regenie_output(self.output_prefix.with_suffix('.pheno1.regenie.gz'), verbose=False)

        self.assertEqual(raw.n, self.n, msg='Number of individuals not recovered')
        self.assertEqual(raw.m, self.m, msg='Number of markers not recovered')

        # The allele frequencies written out have to recover the simulated allele counts.
        # Markers are re-sorted by effect size, so compare them as a multiset
        self.assertListEqual(sorted(np.asarray(raw.R).tolist()), sorted(self.simulation.ac.tolist()), msg='Simulated allele counts are not recovered from the summary statistics')

        # A1FREQ_CASES and N_CASES are written, so the contingency counts are recoverable
        self.assertIsNotNone(raw.A, msg='Case allele counts should be recoverable from the summary statistics')

    def test_profiles(self):

        self.simulation.simulate(self.output_prefix, verbose=False)

        beta_grid = np.linspace(-2.5, 2.5, 101)
        profiles, markers_converged = self.simulation.profiles(beta_grid, 0, max_iter=1000, alpha=0.5, verbose=False)

        self.assertEqual(profiles.shape, (self.m, len(beta_grid)), msg='Profile log-likelihoods have the wrong dimensions')
        self.assertEqual(markers_converged.shape, (self.m,), msg='Convergence flags have the wrong dimensions')
        self.assertTrue(markers_converged.all(), msg='Markers did not converge when estimating profile log-likelihood')
        self.assertTrue(np.all(np.isfinite(profiles)), msg='Profile log-likelihoods are not finite')

    def test_profiles_agree_at_the_null(self):

        self.simulation.simulate(self.output_prefix, verbose=False)

        # At beta = 0 the genetic term drops out, so every marker profiles the same
        # covariate-only model and has to return the same log-likelihood
        beta_grid = np.array([-1.0, 0.0, 1.0])
        profiles, _ = self.simulation.profiles(beta_grid, 0, max_iter=1000, alpha=0.5, verbose=False)

        self.assertTrue(np.allclose(profiles[:, 1], profiles[0, 1], atol=1E-6), msg='Profile log-likelihoods disagree at the null')

    @unittest.skipUnless(shutil.which('plink2'), 'plink2 is not available in the test environment')
    def test_plink(self):

        self.simulation.simulate(self.output_prefix, verbose=False)

        # Run logistic regression using plink2
        plink_return_code = subprocess.call([
            'plink2', '--bfile', self.output_prefix,
            '--pheno', self.output_prefix.with_suffix('.pheno'),
            '--covar', self.output_prefix.with_suffix('.covar'),
            '--glm', 'hide-covar', 'no-firth', 'cols=+a1countcc,+totallelecc',
            '--out', self.output_prefix
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(plink_return_code, 0, msg='plink2 was not able to process the simulated genotypes and phenotypes')

        # Check output summary statistics file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.PHENO1.glm.logistic')), msg='Summary statistics not generated')
        with open(self.output_prefix.with_suffix('.PHENO1.glm.logistic'), 'r') as file:
            line_count = sum(1 for _ in file)
            self.assertEqual(line_count, self.m + 1, msg='Summary statistics file contains the wrong number of sites')

        # Count the number of each genotype using plink2
        plink_return_code = subprocess.call([
            'plink2', '--bfile', self.output_prefix,
            '--geno-counts',
            '--out', self.output_prefix
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(plink_return_code, 0, msg='plink2 was not able to process the simulated genotypes and phenotypes')

        # Check output summary statistics file
        self.assertTrue(os.path.isfile(self.output_prefix.with_suffix('.gcount')), msg='Summary statistics not generated')
        with open(self.output_prefix.with_suffix('.gcount'), 'r') as file:
            line_count = sum(1 for _ in file)
            self.assertEqual(line_count, self.m + 1, msg='Summary statistics file contains the wrong number of sites')

    @classmethod
    def tearDownClass(cls):

        # Remove simulated genotypes and phenotypes from disk
        if os.path.isdir(cls.output_prefix.parent):
            shutil.rmtree(cls.output_prefix.parent)


if __name__ == '__main__':

    unittest.main()
