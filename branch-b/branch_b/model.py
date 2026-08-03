"""Paper-faithful TFT construction through PyTorch Forecasting."""
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss

from .config import ModelConfig


def make_tft(dataset: TimeSeriesDataSet, config: ModelConfig) -> TemporalFusionTransformer:
    # This implementation supplies VSNs, GRN/GLU gating, static contexts,
    # LSTM sequence processing, and interpretable multi-head attention.
    return TemporalFusionTransformer.from_dataset(dataset, learning_rate=config.learning_rate,
        hidden_size=config.hidden_size, attention_head_size=config.attention_head_size, dropout=config.dropout,
        loss=QuantileLoss(quantiles=list(config.quantiles)), output_size=len(config.quantiles),
        log_interval=config.log_every_n_steps, reduce_on_plateau_patience=3,
        # Default mask_bias=-1e9 overflows fp16 (max magnitude ~65504) inside the attention
        # mask's masked_fill under Lightning's precision="16-mixed". The library's own
        # docstring recommends -inf specifically to make mixed-precision training safe.
        mask_bias=-float("inf"))
