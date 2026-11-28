"""Recognize the compatible training code versions for the four-way comparison."""
ORIGINAL_CODE = [
    '3a8da79111255dced57d46c28307146e225621af86e856e2964be1b6f24b51f1',
    'ba92a89feea222f71dee878e38a6a161ba5a5e32b3f2d228d9ca82a43c1ec5a1',
]
XSA_CODE = [
    '54e959f45fb1aa1b995ce84e66761504ce1b5f91daf0c3c46a823d1d98fcd7f6',
    'f261a24d9347d1cb4f48fdf3dfdfff5e6813150ee63f117d2e5e0dce4ff6e791',
]


INIT_CONTROL_CODE = ['b52869ece0c2469e936d46c789f8f3fed3f94d46ac3678370c6b6b7bfd6cd9a2', XSA_CODE[1]]


def comparable_config(config):
    # Only this reviewed extension preserves the original baseline/NSR pipeline.
    # All other hashes and all training settings still require exact equality.
    if config['code'] in (XSA_CODE, INIT_CONTROL_CODE):
        return dict(config, code=ORIGINAL_CODE)
    return config
