from configs import config


def get_status(blur_conf, low_conf, threshold=None):
    """Return 'Accept' or 'Reject' based on a configurable threshold.

    An image is rejected if either blur or low light confidence exceeds the threshold.
    """
    if threshold is None:
        threshold = config.THRESHOLD

    if blur_conf >= threshold or low_conf >= threshold:
        return "Reject"
    return "Accept"