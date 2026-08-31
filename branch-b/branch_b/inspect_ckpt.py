import torch
from pytorch_forecasting import TemporalFusionTransformer

def main():
    ckpt_path = "/app/models/branch_b_production_v1.ckpt"
    model = TemporalFusionTransformer.load_from_checkpoint(ckpt_path, map_location="cpu")
    print("=== MODEL CHECKPOINT INSPECTION ===")
    print(f"Hparams keys: {list(model.hparams.keys())}")
    print(f"Target: {model.dataset_parameters.get('target')}")
    print(f"Quantiles: {model.loss.quantiles}")
    print(f"Max encoder length: {model.dataset_parameters.get('max_encoder_length')}")
    print(f"Max prediction length: {model.dataset_parameters.get('max_prediction_length')}")
    print(f"Group IDs: {model.dataset_parameters.get('group_ids')}")
    print(f"Static categoricals: {model.dataset_parameters.get('static_categoricals')}")
    print(f"Categorical encoders present: {list(model.dataset_parameters.get('categorical_encoders', {}).keys())}")

if __name__ == "__main__":
    main()
