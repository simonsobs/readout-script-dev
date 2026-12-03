"""
Script for running a series of bias steps with different voltages.

Gets the voltages of the detectors, increments by twice the input bias
increment, and runs a bias step.  It then runs another bias step with the
bias incremented only once by the bias increment.  It then returns to the
original bias and runs a final bias step.

python3 pysmurf_det_setup_script.py --rfrac 0.5 --bias-increment 0.1
"""

import argparse
import os

from sodetlib.det_config import DetConfig
from sodetlib.operations import bias_steps
from sodetlib.operations.bias_dets import bias_to_rfrac, bias_to_volt_arr

def float_or_none(value):
    if value.lower() == "none":
        return None
    return float(value)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "rfrac",
        type=float_or_none,
        nargs="?",
        default=None,
    )
    parser.add_argument(
        "bias_increment",
        type=float_or_none,
        nargs="?",
        default=0.1,
    )

    args = parser.parse_args()

    rfrac = args.rfrac
    bias_increment = args.bias_increment

    # get config and controller
    slot = os.environ['SLOT']
    cfg = DetConfig()
    cfg.load_config_files(slot=slot)
    S = cfg.get_smurf_control()
    S.load_tune(cfg.dev.exp['tunefile'])

    # get bias voltage for rfrac
    biases = bias_to_rfrac(S, cfg, rfrac=rfrac, math_only=True)

    # run first with bias minus the bias increment
    incremented_biases = biases - bias_increment
    bias_to_volt_arr(S, cfg, incremented_biases)

    # take the first bias step
    bias_steps.take_bias_steps(S, cfg)

    # increment biases by the bias increment
    incremented_biases = biases + bias_increment
    bias_to_volt_arr(S, cfg, incremented_biases)

    # take second bias step
    bias_steps.take_bias_steps(S, cfg)

    # return to the first bias
    bias_to_volt_arr(S, cfg, biases)
    bias_steps.take_bias_steps(S, cfg)
