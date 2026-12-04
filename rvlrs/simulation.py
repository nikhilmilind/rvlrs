r'''Simulation of rare-variant burden genotypes, phenotypes, and summary statistics.

Provides a single class, `Simulation`, that draws rare-variant burden genotypes from a neutral
site frequency spectrum, simulates a binary phenotype under either a logistic or a
liability threshold model, and writes the result to `plink`-format files. It also provides
methods for reproducing the summary statistics that `regenie` would report for the same
data, and for evaluating individual-level profile log-likelihoods.

Writing `plink`-format files requires the optional `simulation` dependencies.
'''

from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pandas as pd
import scipy as sp
from tqdm import tqdm

_SIMULATION_HINT = (
    'This method requires the optional "simulation" dependencies (`pyplink`). '
    'Install them with:\n\n'
    '    pip install "rvlrs[simulation]"\n'
)


def _require_pyplink():

    r'''Returns the optional `pyplink` dependency.

    Returns:
        pyplink (module): The `pyplink` module.

    Raises:
        ModuleNotFoundError: If `pyplink` is not installed, with instructions for
            installing the optional `simulation` dependencies.
    '''

    try:

        import pyplink

    except ModuleNotFoundError as e:

        raise ModuleNotFoundError(f'{_SIMULATION_HINT}\nOriginal error: {e}') from e

    return pyplink


class Simulation:

    r'''A simulation of rare-variant burden genotypes and phenotypes.

    We assume a logistic model

    \[
        \begin{align*}
            Y_i &\sim \mathrm{Bernoulli} ( m_i ) \\
            \mathrm{logit} ( \mathbf{m} ) &= \mathbf{G} \bm{\upbeta} + \mathbf{X} \bm{\uplambda} \,,
        \end{align*}
    \]

    where $\mathrm{logit}(\cdot)$ is applied component-wise, $\mathbf{G} \in \mathbb{R}^{n\times m}$
    is the genotype matrix, $\mathbf{X} \in \mathbb{R}^{n\times p}$ is the covariate matrix,
    $\bm{\upbeta} \in \mathbb{R}^m$ are the effects of individual variants, and
    $\bm{\uplambda} \in \mathbb{R}^p$ are the covariate effects.

    We simulate the effect sizes as

    \[
        \begin{align*}
            \bm{\upbeta} &\sim \mathcal{N} \left( \bar{\beta} \mathbf{1}, \sigma^2_{\beta} \mathbf{I} \right) \\
            \bm{\uplambda} &\sim \mathcal{N} \left( \mathbf{0}, \sigma^2_{\lambda} \mathbf{I} \right)
        \end{align*}
    \]

    In this simulation, we consider rare variants within a certain range of MAC values, 
    $\ell_j \in \{ a, ..., b \}$. We simulate the site frequency spectrum under neutrality,

    \[
        \mathbb{P}(\mathbf{g}_j^\top \mathbf{1} = \ell) \propto \frac{1}{\ell}
    \]

    for the $j$th site, where $\mathbf{g}_j$ is the $j$th column of $\mathbf{G}$.

    The genotypes, phenotype, and covariates are stored in `plink`-format BED, BIM, and FAM
    files.

    Attributes:
        n (int): The number of individuals.
        m (int): The number of sites.
        p (int): The number of covariates.
        omega (float): The prevalence $\omega$.
        min_R (int): The minimum MAC value to simulate.
        max_R (int): The maximum MAC value to simulate, which defaults to the count
            implied by 1% MAF.
        beta_mean (float): The mean effect size $\bar{\beta}$.
        beta_sd (float): The standard deviation of effect sizes $\sigma_{\beta}$.
        lambd_sd (float): The standard deviation of the covariate effect sizes $\sigma_{\lambda}$.
        generator (numpy.random.Generator): The random number generator.
        ac (numpy.array): The allele count $R$ of each site, of length `m`.
        G (scipy.sparse.csc_array): The matrix of genotypes $\mathbf{G}$, of shape
            `(n, m)`.
        beta (numpy.array): The simulated effect sizes $\bm{\upbeta}$, of length `m`.
        X (numpy.array): The matrix of covariates $\mathbf{X}$, of shape `(n, p)`.
        lambd (numpy.array): The simulated covariate effect sizes $\bm{\uplambda}$, of
            length `p`.
        Y (numpy.array): The binary phenotypes, of shape `(n, n_pheno)`. This is set by
            `simulate` or `simulate_liability_threshold`.
        eta (numpy.array): The covariate values $\bm{\upeta}$ of length `n`. This is only set by
            `simulate`.
        Y_star (numpy.array): The latent liabilities, of shape `(n, n_pheno)`. This is
            only set by `simulate_liability_threshold`.

    Examples:
        To create a simulation for 20,000 individuals with 5,000 rare sites, 20
        covariates, and a prevalence of 10%:

        ```py
        sim = Simulation(20_000, 5_000, 20, 0.1)
        sim.simulate('sim')
        ```

        This will generate `sim.bed`, `sim.bim`, `sim.fam`, `sim.covar`, `sim.pheno`,
        `sim.effects`, and `sim.covar_effects`.

        The same genotypes and covariates can be reused for several phenotypes, and the
        files can be written in the format `regenie` expects:

        ```py
        sim = Simulation(
            n=10_000, m=5_000, p=20, omega=0.1,
            beta_mean=0.01, beta_sd=0.1, lambd_sd=0.1, seed=123
        )
        sim.simulate('data/simulation', n_pheno=10, regenie=True)
        ```

        To draw the phenotype by thresholding a latent liability instead of from the
        logistic model, use `simulate_liability_threshold`. The genetic and covariate
        effects must explain less than unit variance, so the effect size scales usually
        have to be smaller than under the logistic model:

        ```py
        sim = Simulation(n=10_000, m=5_000, p=20, omega=0.1, beta_sd=0.01, lambd_sd=0.1)
        sim.simulate_liability_threshold('data/simulation', regenie=True)

        sim.Y_star  # The latent liabilities, of shape (10_000, 1)
        sim.Y       # The binarized phenotypes, of shape (10_000, 1)
        ```

        Rather than running `regenie` on the written files, its summary statistics can be
        reproduced directly from the simulation. This writes one file per phenotype,
        named `data/simulation.pheno<i>.regenie.gz`, which `ScoreSumStats` can read:

        ```py
        sim.simulate_regenie(
            'data/simulation',
            'data/simulation',
            'data/simulation.pheno',
            'data/simulation.covar'
        )

        sum_stats, _ = ScoreSumStats.from_regenie_output(
            'data/simulation.pheno1.regenie.gz'
        )
        ```

        This is of course slower than `regenie` itself, so if you have it installed on
        your system, use the `regenie` binary to generate summary statistics.

        To check an approximate likelihood against the exact profile log-likelihood,
        evaluate the profile log-likelihood of each site on a grid of effect sizes:

        ```py
        beta_grid = jnp.linspace(-5, 5, 1001)
        profile_ll, convergence = sim.profiles(
            beta_grid, 0, batch_size=10, max_iter=1_000,
            conv_rtol=1E-2, conv_atol=1E-2
        )

        assert convergence.all()
        ```

        The rows of `profile_ll` are ordered by the sites in the simulation, whereas
        summary statistics in `sum_stats` are ordered differently, so the two have to
        be aligned by marker name before they are compared:

        ```py
        idx = sum_stats.df.marker.str.replace('SNP', '').astype(int).values - 1
        profile_ll = profile_ll[idx]
        ```
    '''

    def __init__(
        self, n, m, p, omega, min_R=5, max_R=None,
        beta_mean=-0.1, beta_sd=0.01, lambd_sd=0.1,
        beta=None, lambd=None, seed=None
    ):

        r'''Initializes a new simulation.

        An object to simulate rare-variant burden genotypes and phenotypes. We simulate $n$
        individuals with $m$ markers. The simulation includes $p$ normally-distributed
        covariates.

        The population prevalence is set to $\omega \in (0, 1)$, although the simulation
        does not guarantee this sample prevalence in the realized phenotype.

        The simulation only considers rare variants within a range of MAC values.

        The effect sizes are drawn from a normal distribution with mean $\bar{\beta}$
        and standard deviation $\sigma_{\beta}$.

        The effect sizes for the covariates are drawn from a centered normal distribution
        with standard deviation $\sigma_{\lambda}$.

        To specify custom effect sizes, use the `beta` and `lambd` arguments. These should
        be arrays containing $m$ effect sizes and $p$ effect sizes respectively.

        The genotypes and covariates are drawn here, so they are fixed across every
        phenotype simulated from this object. Only the phenotype itself is drawn by
        `simulate` and `simulate_liability_threshold`.

        Args:
            n (int): The number of individuals.
            m (int): The number of sites.
            p (int): The number of covariates.
            omega (float): The prevalence $\omega$.
            min_R (int): The minimum MAC value $R$ to simulate.
            max_R (int): The maximum MAC value $R$ to simulate. If `None`, this is the
                count implied by 1% MAF.
            beta_mean (float): The mean effect size $\bar{\beta}$.
            beta_sd (float): The standard deviation of effect sizes $\sigma_{\beta}$.
            lambd_sd (float): The standard deviation of the covariate effect sizes $\sigma_{\lambda}$.
            beta (numpy.array): The effect sizes, of length `m`. If `None`, these are
                drawn from the prior.
            lambd (numpy.array): The covariate effect sizes, of length `p`. If `None`,
                these are drawn from the prior.
            seed (int): The seed for the pseudorandom number generator.
        '''

        self.n = n
        self.m = m
        self.p = p
        self.omega = omega
        self.min_R = min_R
        self.max_R = max_R if max_R is not None else int(np.floor(0.01 * 2 * n))
        self.beta_mean = beta_mean
        self.beta_sd = beta_sd
        self.lambd_sd = lambd_sd

        self.generator = np.random.default_rng(seed)

        if beta is None:
            self.beta = self.generator.standard_normal(self.m) * self.beta_sd + self.beta_mean
        else:
            self.beta = np.array(beta)

        if lambd is None:
            self.lambd = self.generator.standard_normal(self.p) * self.lambd_sd
        else:
            self.lambd = np.array(lambd)

        # Randomly generate the allele count for each site
        # The SFS corresponds to the expectation under neutrality
        R_domain = np.arange(self.min_R, self.max_R + 1)
        sfs = (1 / R_domain) / np.sum(1 / R_domain)
        self.ac = self.generator.choice(R_domain, size=self.m, replace=True, p=sfs)

        # Simulate genotypes and store them in a sparse matrix format
        # The genotype matrix is individuals by sites
        # We choose random individuals for each site to harbor LoF variants based on the simulated allele count
        geno_rows = np.hstack([self.generator.choice(np.arange(self.n), size=self.ac[j], replace=False) for j in range(self.m)]).astype(int)
        geno_cols = np.hstack([np.full(self.ac[j], j) for j in range(self.m)]).astype(int)
        data = np.ones(geno_rows.shape).astype(int)

        self.G = sp.sparse.csc_array((data, (geno_rows, geno_cols)), shape=(self.n, self.m), dtype=int)

        # Simulate covariates
        self.X = self.generator.standard_normal((self.n, self.p))

    def __repr__(self):

        r'''A summary of the simulation and what has been simulated so far.'''

        state = 'unsimulated'
        if getattr(self, 'Y_star', None) is not None:
            state = f'liability threshold, n_pheno={self.Y_star.shape[1]}'
        elif getattr(self, 'Y', None) is not None:
            state = f'logistic, n_pheno={self.Y.shape[1]}'

        return (
            f'{type(self).__name__}(n={self.n}, m={self.m}, p={self.p}, '
            f'omega={self.omega:.4g}, R=[{self.min_R}, {self.max_R}], {state})'
        )

    def simulate(self, output_prefix, n_pheno=1, regenie=False, verbose=True):

        r'''Simulates phenotypes under the logistic model and writes output files.

        Draws the phenotypes from the logistic model, then writes the genotypes,
        covariates, phenotypes, and true effect sizes to `plink`-format files under
        `output_prefix`. The written files are `.bed`, `.bim`, `.fam`, `.covar`,
        `.pheno`, `.effects`, and `.covar_effects`.

        The intercept is solved for by Newton's method so that the mean case
        probability (expected sample prevalence) matches the requested prevalence 
        $\omega$. Because the phenotype is then drawn as a Bernoulli variable, the 
        realized case count will differ from $n \omega$.

        To simulate multiple phenotypes from the same fixed genotypes, covariates,
        and effect sizes, use the `n_pheno` argument.

        This sets the `Y` and `eta` attributes.

        Args:
            output_prefix (str): The output prefix to place `plink` genotype and phenotype files.
            n_pheno (int): Number of phenotypes to simulate.
            regenie (bool): Format files for `regenie`, which adds header lines to the
                covariate and phenotype files and codes controls as zero rather than one.
            verbose (bool): Create progress bars.
        '''

        pyplink = _require_pyplink()

        output_prefix = Path(output_prefix)
        output_prefix.parent.mkdir(parents=True, exist_ok=True)

        # Write BED file, which contains the genotypes
        with pyplink.PyPlink(output_prefix, mode='w') as bed:
            for j in tqdm(range(self.m), desc='Writing BED file', disable=(not verbose)):
                bed.write_genotypes(self.G[:, j].todense())

        # Write BIM file, which contains the site information
        with open(output_prefix.with_suffix('.bim'), 'w') as bim:
            for j in tqdm(range(self.m), desc='Writing BIM file', disable=(not verbose)):
                print('1', f'SNP{j+1:012d}', '0', j+1, 'A', 'T', sep='\t', file=bim)

        # Write COVAR file, which contains the covariates
        with open(output_prefix.with_suffix('.covar'), 'w') as fam:
            if regenie:
                print('FID', 'IID', ' '.join([f'COV{i+1}' for i in range(self.p)]), sep=' ', file=fam)
            for i in tqdm(range(self.n), desc='Writing COVAR file', disable=(not verbose)):
                print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', ' '.join([str(x) for x in self.X[i]]), sep=' ', file=fam)

        # Simulate phenotype using genotype value and covariate value
        # Also adjust prevalence based on requested population prevalence
        logit = self.G @ self.beta + self.X @ self.lambd
        logit += sp.optimize.newton(
            lambda x: np.mean(sp.special.expit(logit + x)) - self.omega,
            np.log(self.omega) - np.log(1 - self.omega) - logit.mean(),
            fprime=lambda x: np.mean(sp.special.expit(logit + x) * (1 - sp.special.expit(logit + x)))
        )
        mu = sp.special.expit(logit)
        self.eta = logit - self.G @ self.beta  # Save covariate effects
        self.Y = self.generator.binomial(n=1, p=mu.reshape(-1, 1), size=(self.n, n_pheno))

        # Write FAM file, which contains sample information
        with open(output_prefix.with_suffix('.fam'), 'w') as fam:
            for i in tqdm(range(self.n), desc='Writing FAM file', disable=(not verbose)):
                print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', '0', '0', '0', '-9', sep=' ', file=fam)

        # Write PHENO file, which contains phenotype information
        with open(output_prefix.with_suffix('.pheno'), 'w') as fam:
            if regenie:
                print('FID', 'IID', ' '.join([f'PHENO{i+1}' for i in range(n_pheno)]), sep=' ', file=fam)
                for i in tqdm(range(self.n), desc='Writing PHENO file', disable=(not verbose)):
                    print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', ' '.join([str(x) for x in self.Y[i]]), sep=' ', file=fam)
            else:
                for i in tqdm(range(self.n), desc='Writing PHENO file', disable=(not verbose)):
                    print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', ' '.join([str(x) for x in self.Y[i] + 1]), sep=' ', file=fam)

        # Write effect sizes
        with open(output_prefix.with_suffix('.effects'), 'w') as effects:
            print('marker', 'beta', sep='\t', file=effects)
            for j in tqdm(range(self.m), desc='Writing effects file', disable=(not verbose)):
                print(f'SNP{j+1:012d}', self.beta[j], sep='\t', file=effects)

        # Write covariate effects
        with open(output_prefix.with_suffix('.covar_effects'), 'w') as effects:
            print('covar', 'lambda', sep='\t', file=effects)
            for i in tqdm(range(self.p), desc='Writing covariate effects file', disable=(not verbose)):
                print(f'COV{i+1}', self.lambd[i], sep='\t', file=effects)

    def simulate_liability_threshold(self, output_prefix, n_pheno=1, regenie=False, verbose=True):

        r'''Simulates phenotypes under the liability threshold model and writes output files.

        Instead of the logistic model, the phenotype is generated by thresholding a
        latent liability,

        \[
            \begin{align*}
                Y_i^\star &= \mathbf{G}_i^\top \bm{\upbeta} + \mathbf{x}_i^\top \bm{\uplambda} + \epsilon_i \,, \quad \epsilon_i \sim \mathcal{N} ( 0, \sigma^2_{\epsilon} ) \\
                Y_i &= \mathbb{I} [ Y^\star_i \geq T ] \,,
            \end{align*}
        \]

        where the residual variance $\sigma^2_{\epsilon}$ is chosen so that the liability
        has unit variance, and the threshold $T$ is the $(1 - \omega)$ quantile of the
        realized liabilities. Unlike `simulate`, this reproduces the requested prevalence
        $\omega$ exactly, up to the resolution of the empirical quantile.

        The same files are written as by `simulate`.

        To simulate multiple phenotypes from the same fixed genotypes, covariates,
        and effect sizes, use the `n_pheno` argument.

        This sets the `Y` and `Y_star` attributes.

        Args:
            output_prefix (str): The output prefix to place `plink` genotype and phenotype files.
            n_pheno (int): Number of phenotypes to simulate.
            regenie (bool): Format files for `regenie`, which adds header lines to the
                covariate and phenotype files and codes controls as zero rather than one.
            verbose (bool): Create progress bars.

        Raises:
            RuntimeError: If the genetic and covariate effects already explain at least
                unit variance, which leaves no room for the residual.
        '''

        pyplink = _require_pyplink()

        output_prefix = Path(output_prefix)
        output_prefix.parent.mkdir(parents=True, exist_ok=True)

        # Write BED file, which contains the genotypes
        with pyplink.PyPlink(output_prefix, mode='w') as bed:
            for j in tqdm(range(self.m), desc='Writing BED file', disable=(not verbose)):
                bed.write_genotypes(self.G[:, j].todense())

        # Write BIM file, which contains the site information
        with open(output_prefix.with_suffix('.bim'), 'w') as bim:
            for j in tqdm(range(self.m), desc='Writing BIM file', disable=(not verbose)):
                print('1', f'SNP{j+1:012d}', '0', j+1, 'A', 'T', sep='\t', file=bim)

        # Write COVAR file, which contains the covariates
        with open(output_prefix.with_suffix('.covar'), 'w') as fam:
            if regenie:
                print('FID', 'IID', ' '.join([f'COV{i+1}' for i in range(self.p)]), sep=' ', file=fam)
            for i in tqdm(range(self.n), desc='Writing COVAR file', disable=(not verbose)):
                print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', ' '.join([str(x) for x in self.X[i]]), sep=' ', file=fam)

        # Simulate liability
        self.Y_star = self.G @ self.beta + self.X @ self.lambd
        if np.var(self.Y_star) >= 1.0:
            raise RuntimeError('Explained variance of the liability model is too large')
        resid_var = 1.0 - np.var(self.Y_star)
        self.Y_star = self.Y_star[:, None] + self.generator.normal(scale=np.sqrt(resid_var), size=(self.n, n_pheno))

        # Generate phenotype by "binarization" at a threshold that generates the required prevalence
        threshold = np.quantile(self.Y_star, 1 - self.omega)
        self.Y = (self.Y_star >= threshold).astype(int)

        # Write FAM file, which contains sample information
        with open(output_prefix.with_suffix('.fam'), 'w') as fam:
            for i in tqdm(range(self.n), desc='Writing FAM file', disable=(not verbose)):
                print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', '0', '0', '0', '-9', sep=' ', file=fam)

        # Write PHENO file, which contains phenotype information
        with open(output_prefix.with_suffix('.pheno'), 'w') as fam:
            if regenie:
                print('FID', 'IID', ' '.join([f'PHENO{i+1}' for i in range(n_pheno)]), sep=' ', file=fam)
                for i in tqdm(range(self.n), desc='Writing PHENO file', disable=(not verbose)):
                    print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', ' '.join([str(x) for x in self.Y[i]]), sep=' ', file=fam)
            else:
                for i in tqdm(range(self.n), desc='Writing PHENO file', disable=(not verbose)):
                    print(f'FAM{i+1:06d}', f'SAMPLE{i+1:06d}', ' '.join([str(x) for x in self.Y[i] + 1]), sep=' ', file=fam)

        # Write effect sizes
        with open(output_prefix.with_suffix('.effects'), 'w') as effects:
            print('marker', 'beta', sep='\t', file=effects)
            for j in tqdm(range(self.m), desc='Writing effects file', disable=(not verbose)):
                print(f'SNP{j+1:012d}', self.beta[j], sep='\t', file=effects)

        # Write covariate effects
        with open(output_prefix.with_suffix('.covar_effects'), 'w') as effects:
            print('covar', 'lambda', sep='\t', file=effects)
            for i in tqdm(range(self.p), desc='Writing covariate effects file', disable=(not verbose)):
                print(f'COV{i+1}', self.lambd[i], sep='\t', file=effects)

    def simulate_regenie(
        self, plink_prefix, regenie_prefix, pheno_file, covar_file,
        max_iter=100, alpha=0.5, verbose=True
    ):
        
        r'''Simulates `regenie` output using the simulation data.

        After running a simulation and storing the output to `plink`-format files,
        we use this to simulate `regenie`'s outputs. We run actual association tests
        using the fast score-based method implemented in `regenie`[^regenie].

        The covariate-only null model is fit once per phenotype by iteratively reweighted
        least squares, and each marker is then tested by the score test at the null fit.
        One gzipped output file is written per phenotype, named
        `<regenie_prefix>.pheno<i>.regenie.gz`, with the columns `regenie` reports.

        [^regenie]:
            Mbatchou J *et al.* Computationally efficient whole-genome regression for quantitative and binary traits.
            *Nature Genetics*. 53(7):1097-1103, 2021.
            <https://doi.org/10.1038/s41588-021-00870-7>

        Args:
            plink_prefix (str): The prefix for the `plink`-format files.
            regenie_prefix (str): The prefix used for output files generated by `regenie`.
            pheno_file (str): The phenotype file generated by the simulation, which must
                be in `regenie` format with `FID` and `IID` columns.
            covar_file (str): The covariate file generated by the simulation, which must
                be in `regenie` format with `FID` and `IID` columns.
            max_iter (int): The maximum iterations for fitting the null model.
            alpha (float): The dampening factor for the Newton step when fitting the null model.
            verbose (bool): Create progress bar.
        '''

        pyplink = _require_pyplink()

        plink_prefix = Path(plink_prefix)
        regenie_prefix = Path(regenie_prefix)
        pheno_file = Path(pheno_file)
        covar_file = Path(covar_file)

        # Read BIM file for genotype information
        with pyplink.PyPlink(plink_prefix, mode='r') as bed:
            bim = bed.get_bim()

        n_genes = len(bim)

        # Read phenotype file
        pheno = pd.read_table(pheno_file, sep=' ')
        pheno = pheno.set_index(['FID', 'IID'])
        n_indiv, n_pheno = pheno.shape
        Y = pheno.values

        # Calculate allele freqnecies of markers
        a1_freq = np.empty(n_genes)
        a1_freq_cases = np.empty((n_genes, n_pheno))
        n_cases = np.empty((n_genes, n_pheno))
        a1_freq_controls = np.empty((n_genes, n_pheno))
        n_controls = np.empty((n_genes, n_pheno))

        with pyplink.PyPlink(plink_prefix, mode='r') as bed:
            for j, (_, geno) in tqdm(enumerate(bed.iter_geno()), desc='Calculating allele frequency', total=n_genes, disable=(not verbose)):
                a1_freq[j] = geno.sum() / (2 * n_indiv)
                a1_freq_cases[j] = (Y.T @ geno) / (2 * Y.sum(axis=0))
                n_cases[j] = Y.sum(axis=0)
                a1_freq_controls[j] = ((1 - Y).T @ geno) / (2 * (1 - Y).sum(axis=0))
                n_controls[j] = (1 - Y).sum(axis=0)

        # Read covariate file and process covariates
        covar = pd.read_table(covar_file, sep=' ')
        covar = covar.set_index(['FID', 'IID'])
        n_covar = covar.shape[1]
        X = covar.values
        X_int = np.concatenate((
            np.ones(n_indiv)[:, None],
            X
        ), axis=1)

        ### Process each phenotype

        beta_hat = np.empty((n_pheno, n_genes))
        se_hat = np.empty((n_pheno, n_genes))

        for i in range(n_pheno):

            lambd = np.zeros(n_covar + 1)

            # Use iterative reweighted least squares (IRLS) to fit the null model
            for _ in tqdm(range(max_iter), desc='Fitting null model', disable=(not verbose)):

                mu = X_int @ lambd
                pi = sp.special.expit(mu)

                w_sqrt = np.sqrt(pi * (1 - pi))
                w_inv = 1 / (w_sqrt**2)

                z_star = w_sqrt * (mu + w_inv * (Y[:, i] - pi))
                X_star = w_sqrt[:, None] * X_int

                lambd_new = np.linalg.solve(X_star.T @ X_star, X_star.T @ z_star)

                delta = lambd_new - lambd
                lambd += alpha * delta

                if np.isclose(np.linalg.norm(delta), 0.0):
                    break

            # The fit values from the null model with covariates only
            pi_tilde = sp.special.expit(X_int @ lambd)

            # For each marker, run the fast score-based test
            # Save the estimated effect sizes and standard errors
            with pyplink.PyPlink(plink_prefix, mode='r') as bed:
                for j, (_, geno) in tqdm(enumerate(bed.iter_geno()), desc='Estimating effects', total=n_genes, disable=(not verbose)):
                    G_tilde = geno - X_int @ np.linalg.solve(X_int.T @ X_int, X_int.T @ geno)
                    S = G_tilde.T @ (Y[:, i] - pi_tilde)
                    se_hat[i, j] = 1 / np.sqrt((pi_tilde * (1 - pi_tilde) * G_tilde).T @ G_tilde)
                    beta_hat[i, j] = S * se_hat[i, j]**2

            chisq = (beta_hat[i, :] / se_hat[i, :])**2

            # Generate `regenie` output files
            # CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ A1FREQ_CASES A1FREQ_CONTROLS N N_CASES N_CONTROLS TEST BETA SE CHISQ LOG10P EXTRA
            regenie_output = bim[['chrom', 'pos', 'a1', 'a2']].copy()
            regenie_output.insert(2, 'id', regenie_output.index)
            regenie_output['a1_freq'] = a1_freq
            regenie_output['a1_freq_cases'] = a1_freq_cases[:, i]
            regenie_output['a1_freq_controls'] = a1_freq_controls[:, i]
            regenie_output['n'] = n_indiv
            regenie_output['n_cases'] = n_cases[:, i].astype(int)
            regenie_output['n_controls'] = n_controls[:, i].astype(int)
            regenie_output['test'] = 'ADD'
            regenie_output['beta'] = beta_hat[i, :]
            regenie_output['se'] = se_hat[i, :]
            regenie_output['chisq'] = chisq
            regenie_output['log10p'] = -sp.stats.chi2.logsf(chisq, df=1) / np.log(10)
            regenie_output['extra'] = 'NA'
            regenie_output = regenie_output.reset_index(drop=True)
            regenie_output.columns = [
                'CHROM', 'GENPOS', 'ID', 'ALLELE0', 'ALLELE1',
                'A1FREQ', 'A1FREQ_CASES', 'A1FREQ_CONTROLS',
                'N', 'N_CASES', 'N_CONTROLS',
                'TEST', 'BETA', 'SE', 'CHISQ', 'LOG10P', 'EXTRA'
            ]

            regenie_output.to_csv(regenie_prefix.with_suffix(f'.pheno{i+1}.regenie.gz'), sep=' ', index=None)

    def profiles(self, beta_grid, pheno_id, batch_size=100, max_iter=100, conv_rtol=1E-5, conv_atol=1E-4, alpha=0.5, verbose=True):

        r'''Estimate the profile log-likelihoods.
        
        The profile log-likelihood is

        \[
            \ell (\beta) = \sup_{\boldsymbol{\uplambda}} \ell (\beta, \boldsymbol{\uplambda}) \,,
        \]

        where $\ell (\beta, \boldsymbol{\uplambda})$ is the logistic regression
        likelihood for the gene-level model. The gene-level model fits one gene at a 
        time, and is not the full model used for simulation.

        We estimate this using an efficient implementation of iteratively reweighted
        least squares (IRLS).

        Markers are processed in batches so that the genotype matrix is never loaded into
        memory in full. Within a batch, the grid is swept sequentially and each point
        warm-starts the IRLS fit from the previous point's covariate effects.

        Args:
            beta_grid (numpy.array): A one-dimensional grid of points to evaluate the profile log-likelihood on.
            pheno_id (int): The index of the phenotype to estimate profiles for.
            batch_size (int): The number of markers to process per batch.
            max_iter (int): The maximum iterations to identify the profile likelihood point.
            conv_rtol (float): The relative tolerance for convergence.
            conv_atol (float): The absolute tolerance for convergence.
            alpha (float): The dampening parameter for the step, between 0 and 1.
            verbose (bool): Create progress bar.

        Returns:
            profile_ll (jax.Array): The profile log-likelihood, of shape
                `(m, len(beta_grid))`.
            convergence (jax.Array): Whether IRLS converged at all grid points, with one
                entry per site.
        '''

        X_with_int = jnp.concatenate((
            jnp.ones(self.n)[:, None],
            self.X
        ), axis=1)

        Y = self.Y[:, pheno_id]

        @jax.jit
        def process_beta(carry, beta):

            lambd, G = carry

            @jax.jit
            def irls_step(value):

                lambd, _, iter = value

                mu = G * beta + X_with_int @ lambd
                pi = jsp.special.expit(mu)

                w_sqrt = jnp.sqrt(pi * (1 - pi))
                w_inv = 1 / (w_sqrt**2)

                z_star = w_sqrt * (mu + w_inv * (Y - pi))
                X_star = w_sqrt[:, None] * X_with_int

                lambd_new = jnp.linalg.solve(X_star.T @ X_star, X_star.T @ z_star)

                delta = lambd_new - lambd
                lambd_new += alpha * delta

                return lambd_new, jnp.linalg.norm(delta), iter + 1

            @jax.jit
            def irls_cond(value):

                _, delta, iter = value
                cond_1 = ~jnp.isclose(delta, 0.0, rtol=conv_rtol, atol=conv_atol)
                cond_2 = iter < max_iter
                return cond_1 & cond_2
            
            lambd, _, iter = jax.lax.while_loop(
                irls_cond, irls_step, (lambd, jnp.inf, 0)
            )

            mu = G * beta + X_with_int @ lambd
            pi = jsp.special.expit(mu)
            profile_ll = (Y * jnp.log(pi) + (1 - Y) * jnp.log(1 - pi)).sum()
            return (lambd, G), (profile_ll, iter < max_iter)

        @jax.jit
        def get_profile(G):

            lambd = jnp.zeros(1 + self.p)

            _, (profile_ll, convergence) = jax.lax.scan(
                process_beta, (lambd, G), beta_grid
            )

            return profile_ll, convergence.all()

        get_profile_batch = jax.vmap(get_profile)

        # Use a standard for loop to avoid loading the entire genotype matrix into memory
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        profile_lls = []
        convergences = []

        for batch_indices in tqdm(indices, disable=(not verbose)):

            G = jnp.array(self.G[:, batch_indices].toarray()).T
            profile_ll, convergence = get_profile_batch(G)

            profile_ll.block_until_ready()

            profile_lls.append(profile_ll)
            convergences.append(convergence)

        profile_ll = jnp.vstack(profile_lls)[:self.m]
        convergence = jnp.hstack(convergences)[:self.m]

        return profile_ll, convergence
