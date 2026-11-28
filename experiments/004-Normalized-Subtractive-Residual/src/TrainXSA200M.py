"""Train XSA alone, then XSA with first-block NSR, using the original 200M settings."""
from Model import XSA_VARIANTS
from Train200M import main


if __name__ == '__main__':
    main(XSA_VARIANTS, __doc__)
