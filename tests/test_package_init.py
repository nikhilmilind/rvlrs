import subprocess
import sys
import unittest

import jax

import rvlrs


def run_python(source, env=None):

    r'''Runs a snippet in a fresh interpreter and returns its stripped output.'''

    return subprocess.run(
        [sys.executable, '-c', source],
        capture_output=True, text=True, check=True, env=env
    ).stdout.strip()


class TestPackageExports(unittest.TestCase):

    def test_version(self):

        self.assertIsInstance(rvlrs.__version__, str, msg='The version should be a string')
        self.assertRegex(rvlrs.__version__, r'^\d+\.\d+\.\d+', msg='The version should look like a release number')

    def test_all_names_are_resolvable(self):

        for name in rvlrs.__all__:
            self.assertIsNotNone(getattr(rvlrs, name), msg=f'{name} is listed in __all__ but does not resolve')

    def test_all_is_sorted_and_unique(self):

        self.assertListEqual(rvlrs.__all__, sorted(rvlrs.__all__), msg='__all__ should be sorted')
        self.assertEqual(len(rvlrs.__all__), len(set(rvlrs.__all__)), msg='__all__ should not repeat a name')

    def test_the_documented_entry_points_are_exported(self):

        # The classes the usage documentation tells a reader to start from
        for name in [
            'SinhTrapezoidInfIntegrator', 'EBOptions', 'HMCOptions',
            'LinearInterp', 'ScoreEB', 'ScoreGMM', 'ScoreRVLRS', 'ScoreSumStats'
        ]:
            self.assertIn(name, rvlrs.__all__, msg=f'{name} is missing from __all__')
            self.assertTrue(hasattr(rvlrs, name), msg=f'{name} is not exported')

    def test_simulation_is_not_exported(self):

        # The simulator is a testing utility, imported from its own module
        self.assertNotIn('Simulation', rvlrs.__all__, msg='Simulation should not be listed in __all__')
        self.assertFalse(hasattr(rvlrs, 'Simulation'), msg='Simulation should not be exported')


class TestPackageDoublePrecision(unittest.TestCase):

    r'''Importing the package enables 64-bit floating point in `jax`.

    The likelihood reconstruction recovers contingency counts from the score and evaluates
    log-likelihoods whose dynamic range exceeds what `float32` can represent, so double
    precision is turned on process-wide at import. Because that is a global, one-way switch,
    the tests that check the opt-out run in a fresh interpreter.
    '''

    def test_double_precision_is_enabled(self):

        self.assertTrue(jax.config.jax_enable_x64, msg='Importing rvlrs should enable double precision')

    def test_arrays_default_to_double_precision(self):

        # The flag is only useful if it reaches the arrays the package builds
        import jax.numpy as jnp

        self.assertEqual(jnp.zeros(1).dtype, jnp.float64, msg='Arrays should default to double precision')
        self.assertEqual(jnp.array([1.0]).dtype, jnp.float64, msg='Arrays should default to double precision')

    def test_double_precision_is_enabled_in_a_fresh_interpreter(self):

        output = run_python('import jax, rvlrs; print(jax.config.jax_enable_x64)')

        self.assertEqual(output, 'True', msg='A fresh interpreter should get double precision from the import')

    def test_the_environment_variable_opts_out(self):

        # The documented escape hatch, which has to be set before the import runs
        environment = dict(**_clean_environment(), RVLRS_DISABLE_X64='1')

        output = run_python('import jax, rvlrs; print(jax.config.jax_enable_x64)', env=environment)

        self.assertEqual(output, 'False', msg='RVLRS_DISABLE_X64=1 should leave double precision off')

    def test_only_the_exact_value_opts_out(self):

        # The check is against the string '1', so anything else leaves the default alone.
        # This keeps a stray or empty value from silently changing the precision
        for value in ['0', '', 'true', 'yes', '11']:

            environment = dict(**_clean_environment(), RVLRS_DISABLE_X64=value)

            output = run_python('import jax, rvlrs; print(jax.config.jax_enable_x64)', env=environment)

            self.assertEqual(output, 'True', msg=f'RVLRS_DISABLE_X64={value!r} should not disable double precision')

    def test_opting_out_gives_single_precision_arrays(self):

        environment = dict(**_clean_environment(), RVLRS_DISABLE_X64='1')

        output = run_python('import rvlrs, jax.numpy as jnp; print(jnp.zeros(1).dtype)', env=environment)

        self.assertEqual(output, 'float32', msg='Opting out should leave arrays in single precision')


def _clean_environment():

    r'''Returns the current environment without the opt-out variable set.'''

    import os

    return {key: value for key, value in os.environ.items() if key != 'RVLRS_DISABLE_X64'}


if __name__ == '__main__':

    unittest.main()
