import numpy as np


def sigmoid_rampup(current_epoch, rampup_length):
    """
    Sigmoid ramp-up function for gradually increasing a weight over training.
    Args:
        current_epoch: current training epoch
        rampup_length: number of epochs over which to ramp up (0 returns 1.0 immediately)
    Returns:
        float in [0, 1]
    """
    if rampup_length == 0:
        return 1.0
    current = np.clip(current_epoch, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))
