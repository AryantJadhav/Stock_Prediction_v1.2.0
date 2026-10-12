"""Branch E settings. Every number that decides the result lives here and is frozen with
the pre-registered gate (BRANCH_E_PREREGISTERED_GATE.md)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

BRANCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BRANCH_ROOT.parent
ANNOUNCEMENTS_DIR = BRANCH_ROOT / "data" / "nse"
ARTIFACTS = BRANCH_ROOT / "artifacts"
MODELS = BRANCH_ROOT / "models"
HF_CACHE = BRANCH_ROOT / ".hf_cache"


@dataclass(frozen=True)
class Settings:
    # --- what counts as a crash -------------------------------------------------------
    crash_threshold: float = -0.05        # reaction-day return minus market <= -5 %
    min_turnover: float = 1e7             # median daily turnover over prior 20 days >= Rs 1 crore
    turnover_window: int = 20
    series: tuple[str, ...] = ("EQ", "BE", "BZ")

    # --- market session (IST) ------------------------------------------------------------
    open_time: dt.time = dt.time(9, 15)
    close_time: dt.time = dt.time(15, 30)

    # --- splits (by reaction day) ------------------------------------------------------
    train_start: dt.date = dt.date(2021, 1, 1)
    val_start: dt.date = dt.date(2024, 1, 1)
    test_start: dt.date = dt.date(2024, 7, 1)
    embargo_days: int = 5                 # trading days dropped before each later split

    # --- text model ---------------------------------------------------------------------
    finbert: str = "ProsusAI/finbert"
    max_tokens: int = 128
    batch_size: int = 256

    # --- heads --------------------------------------------------------------------------
    hidden: int = 128
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 30
    patience: int = 5
    batch: int = 2048
    seeds: tuple[int, ...] = (42, 43, 44)
    combo_alpha: float = 0.5              # Combo Loss = a * weighted CE + (1 - a) * Dice

    # --- off-policy PPO -----------------------------------------------------------------
    reward_tp: float = 20.0               # flagged a real crash
    reward_fn: float = -20.0              # missed a crash (the error the synopsis targets)
    reward_fp: float = -1.0               # false alarm
    reward_tn: float = 0.0
    ppo_iterations: int = 20
    ppo_epochs: int = 4
    ppo_clip: float = 0.2
    ppo_entropy: float = 0.01
    behaviour_eps: float = 0.1            # behaviour policy = (1 - eps) * last policy + eps * uniform
    ppo_lr: float = 3e-4

    # --- evaluation ---------------------------------------------------------------------
    false_alarm_rate: float = 0.10        # threshold set on validation to flag 10 % of non-crashes
    bootstrap: int = 1000

    # --- announcement types treated as routine paperwork (dropped before modelling) ------
    routine: frozenset = field(default_factory=lambda: frozenset(s.lower() for s in (
        "Analysts/Institutional Investor Meet/Con. Call Updates",
        "Schedule of Analysts/Institutional Investor Meet/Con. Call",
        "Transcript of Analysts/Institutional Investor Meet/Con. Call",
        "Recording of Analysts/Institutional Investor Meet/Con. Call",
        "Copy of Newspaper Publication",
        "Newspaper Advertisements",
        "Loss of Share Certificates",
        "Loss of share certificate",
        "Issue of Duplicate Share Certificate",
        "Trading Window",
        "Closure of trading window",
        "Certificate under SEBI (Depositories and Participants) Regulations, 2018",
        "Shareholders meeting",
        "Annual General Meeting",
        "Extra Ordinary Meeting",
        "Postal Ballot",
        "Book Closure",
        "Record Date",
        "Annual Secretarial Compliance Report",
        "Monitoring Agency Report",
        "Statement of deviation(s) or variation(s) under Reg. 32",
        "Corrigendum",
        "Committee Meeting Updates",
        "Annual Disclosure",
        "Code of Conduct under SEBI(PIT) Reg., 2015",
        "Structural Digital Database",
        "Address Change",
        "Registrar & Share Transfer Agent Update",
        "Change in Company Secretary/Compliance Officer",
        "Communication to shareholders as per Reg 30",
    )))


SETTINGS = Settings()
