"""Blaze2Spine: BlazePose to Motion Capture"""

__version__ = "0.1.0"

from blaze2spine.modules.models import (
    MotionTransformer,
    TemporalTransfomerEncoder,
    TransformerBlock,
    CausalSelfAttention,
    FeedForward,
    PositionalEncoding,
    LayerNorm,
    QuickGELU
)

from blaze2spine.modules.data_loader import PoseSequenceDataset
from blaze2spine.modeling.loss import MotionLoss
from blaze2spine.modeling.eval_motion import MotionEvaluator, evaluate_motion

from blaze2spine.utils.checkpoint import save_checkpoint, load_checkpoint, auto_resume
from blaze2spine.utils.logging_ import setup_logging
from blaze2spine.utils.train_utils import (
    CudaPreFetcher,
    set_random_seed,
    Timer,
    get_timestamp,
    init_distributed_mode
)

__all__ = [
    # Models
    "MotionTransformer",
    "TemporalTransfomerEncoder",
    "TransformerBlock",
    "CausalSelfAttention",
    "FeedForward",
    "PositionalEncoding",
    "LayerNorm",
    "QuickGELU",
    # Data
    "PoseSequenceDataset",
    # Loss
    "MotionCorrectionLoss",
    "LossBase",
    # Evaluation
    "MotionEvaluator",
    "evaluate_motion",
    # Utilities
    "save_checkpoint",
    "load_checkpoint",
    "auto_resume",
    "setup_logging",
    "CudaPreFetcher",
    "set_random_seed",
    "Timer",
    "get_timestamp",
    "init_distributed_mode",
]
