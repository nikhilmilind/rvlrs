import unittest

from rvlrs import inference


class TestInferenceExports(unittest.TestCase):

    r'''The priors and the public surface of the package.'''

    def test_eager_priors_are_exported(self):

        # Every prior needs only the core dependencies
        for name in [
            'ASHHalfNormalPrior', 'ASHPrior', 'GeneSetPrior', 'LinearGeneBayesPrior',
            'LinearPrior', 'NormalPrior', 'SpikeAndSlabGammaPrior', 'SpikeAndSlabNormalPrior'
        ]:
            self.assertTrue(hasattr(inference, name), msg=f'{name} is not exported')
            self.assertIn(name, inference.__all__, msg=f'{name} is missing from __all__')

    def test_all_names_are_resolvable(self):

        for name in inference.__all__:
            self.assertIsNotNone(getattr(inference, name), msg=f'{name} is listed in __all__ but does not resolve')

    def test_the_boosted_prior_is_gone(self):

        # GeneBayesPrior was removed along with its optional dependencies
        self.assertNotIn('GeneBayesPrior', inference.__all__, msg='GeneBayesPrior should not be exported')
        self.assertFalse(hasattr(inference, 'GeneBayesPrior'), msg='GeneBayesPrior should not resolve')


if __name__ == '__main__':

    unittest.main()
