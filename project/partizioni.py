"""Partizione per soggetto usata prima della LOSO su tutti i 53 ID."""

from iomtlab import config


VALIDATION = ("2", "8", "14", "15", "32", "33", "42", "43", "44", "49", "53")
TEST = ("10", "12", "17", "26", "29", "30", "40", "41", "47", "48", "54")
SPLIT_SEED = 42


def historical_split():
    """Lista [train, validation, test] del confronto 31/11/11 già condotto."""
    subjects = set(config.ALL_SUBJECTS)
    train = sorted(subjects.difference(VALIDATION, TEST), key=int)
    return [train, list(VALIDATION), list(TEST)]
