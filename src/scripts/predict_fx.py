"""
predict_fx.py
=============
Direct CLI tool to:
1. Predict the Audio Effects Chain from any (Dry, Wet) audio pair.
2. Predict and display specific effect knob values (e.g. Chorus parameters)
   in both normalized [0, 1] and physical DSP units.

Usage Examples:
---------------
1. Predict Complete Audio Chain:
   python3 src/scripts/predict_fx.py --dry data/test_audio/pair_test/Dry.wav --wet data/test_audio/pair_test/wet.wav

2. Predict Chorus Parameter Values specifically:
   python3 src/scripts/predict_fx.py --dry data/test_audio/pair_test/Dry.wav --wet data/test_audio/pair_test/wet.wav --effect Chorus

3. Predict Any Specific Effect (e.g. EQ, Reverb, Distortion, Delay):
   python3 src/scripts/predict_fx.py --dry data/test_audio/pair_test/Dry.wav --wet data/test_audio/pair_test/wet.wav --effect Reverb
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # src/
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from common.audio_io import load_audio
from common.config_loader import load_effects_config
from common.parameter_mapper import ParameterMapper
from dataset.dapn_dataset import PARAM_OFFSETS, PARAM_SCHEMA, SUPPORTED_EFFECTS
from models.inverse_fx_net import InverseFXNet


from common.audio_types import EffectParameterSpec


def get_physical_mappers():
    """Load parameter mappers from effects_config.yaml."""
    try:
        cfg = load_effects_config()
        effects_data = cfg.get("effects", {})
        mappers = {}
        for eff_name, eff_dict in effects_data.items():
            mappers[eff_name] = {}
            for p_name, p_info in eff_dict.get("parameters", {}).items():
                spec = EffectParameterSpec(
                    name=p_name,
                    normalized_min=p_info["normalized_range"][0],
                    normalized_max=p_info["normalized_range"][1],
                    physical_min=p_info["physical_range"][0],
                    physical_max=p_info["physical_range"][1],
                    unit=p_info.get("unit", ""),
                    mapping_type=p_info.get("mapping_type", "linear"),
                    required=p_info.get("required", True),
                )
                mappers[eff_name][p_name] = ParameterMapper(spec)
        return mappers
    except Exception:
        return {}


def main():
    parser = argparse.ArgumentParser(description="Predict Audio Effects Chain & Parameter Values using trained InverseFXNet")
    parser.add_argument("--dry", type=str, required=True, help="Path to clean Dry audio WAV")
    parser.add_argument("--wet", type=str, required=True, help="Path to target Wet audio WAV")
    parser.add_argument("--effect", type=str, default=None, choices=SUPPORTED_EFFECTS + [e.lower() for e in SUPPORTED_EFFECTS],
                        help="Inspect specific effect parameter values (e.g. Chorus, Reverb, EQ)")
    parser.add_argument("--checkpoint", type=str, default="trained_models/checkpoints_v2/best_model.pth", help="Model checkpoint path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold probability (default: 0.5)")
    parser.add_argument("--allowed-effects", nargs="+", default=["EQ", "Compressor", "Reverb"],
                        help="Constrain prediction and order decoding to a subset (default: EQ Compressor Reverb)")
    parser.add_argument("--export-json", type=str, default=None,
                        help="Save the predicted chain to a JSON file (to pass to the RL agent)")
    args = parser.parse_args()

    dry_path = Path(args.dry)
    wet_path = Path(args.wet)
    ckpt_path = Path(args.checkpoint)

    if not dry_path.exists():
        print(f"Error: Dry audio not found: {dry_path}")
        return
    if not wet_path.exists():
        print(f"Error: Wet audio not found: {wet_path}")
        return
    if not ckpt_path.exists():
        print(f"Error: Checkpoint not found: {ckpt_path}")
        return

    # Normalize allowed effects if specified
    allowed_effects_set = None
    if args.allowed_effects:
        allowed_effects_set = set()
        for ae in args.allowed_effects:
            for se in SUPPORTED_EFFECTS:
                if ae.lower() == se.lower():
                    allowed_effects_set.add(se)

    # Load audio
    dry_audio, sr = load_audio(dry_path)
    wet_audio, _ = load_audio(wet_path)

    # Use first 2 seconds for model inference
    max_len = sr * 2
    dry_in = dry_audio[..., :max_len].unsqueeze(0)
    wet_in = wet_audio[..., :max_len].unsqueeze(0)

    # Load model
    model = InverseFXNet()
    try:
        model.load_checkpoint(ckpt_path)  # strict: legacy checkpoints have no order decoder
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(2)
    model.eval()

    with torch.no_grad():
        emb = model.encode(dry_in, wet_in)
        probs = torch.sigmoid(model.presence_head(emb))[0]
        if allowed_effects_set is not None:
            for e_idx, effect_name in enumerate(SUPPORTED_EFFECTS):
                if effect_name not in allowed_effects_set:
                    probs[e_idx] = 0.0
        params = model.param_head(emb)[0]
        decoded, dec_probs = model.decode_order(emb, min_length=1, max_length=len(SUPPORTED_EFFECTS),
                                                allowed_effects=allowed_effects_set)
    decoded_names = [SUPPORTED_EFFECTS[t] for t in decoded[0]]

    mappers = get_physical_mappers()

    # Normalize effect argument if provided
    selected_effect = None
    if args.effect:
        for eff in SUPPORTED_EFFECTS:
            if eff.lower() == args.effect.lower():
                selected_effect = eff
                break

    print("=" * 70)
    print("        INVERSE FX CHAIN PREDICTOR: INFERENCE REPORT")
    print("=" * 70)
    print(f"Dry Audio : {dry_path.resolve()}")
    print(f"Wet Audio : {wet_path.resolve()}")
    print("-" * 70)

    # -------------------------------------------------------------
    # 1. SPECIFIC EFFECT PARAMETER INSPECTION (e.g. CHORUS)
    # -------------------------------------------------------------
    if selected_effect:
        e_idx = SUPPORTED_EFFECTS.index(selected_effect)
        eff_prob = probs[e_idx].item()
        is_active = eff_prob >= args.threshold
        status_str = "ACTIVE (Predicted ON)" if is_active else "BYPASSED (Predicted OFF)"

        print(f"\n>>> [{selected_effect.upper()} PARAMETER VALUE PREDICTION] <<<")
        print(f"  Detection Probability : {eff_prob * 100:.2f}%  --> {status_str}")
        print(f"  Decision Threshold    : {args.threshold * 100:.1f}%\n")

        start_idx, end_idx = PARAM_OFFSETS[selected_effect]
        param_names = PARAM_SCHEMA[selected_effect]
        eff_params_norm = params[start_idx:end_idx]

        print(f"  {'Parameter':<16} | {'Normalized [0, 1]':<18} | {'Physical DSP Value'}")
        print("  " + "-" * 58)

        for p_name, p_norm_tensor in zip(param_names, eff_params_norm):
            p_norm = p_norm_tensor.item()
            # Convert to physical if mapper available
            phys_str = "N/A"
            if selected_effect in mappers and p_name in mappers[selected_effect]:
                mapper = mappers[selected_effect][p_name]
                phys_val = mapper.to_physical(torch.tensor(p_norm)).item()
                unit = getattr(mapper._spec, "unit", "")
                phys_str = f"{phys_val:.3f} {unit}".strip()

            print(f"  {p_name:<16} | {p_norm:>10.4f}           | {phys_str}")

        print("=" * 70)
        return

    # -------------------------------------------------------------
    # 2. COMPLETE AUDIO CHAIN PREDICTION
    # -------------------------------------------------------------
    print("\n[1] ALL EFFECT DETECTION PROBABILITIES:")
    print(f"  {'Effect':<14} | {'Confidence':<12} | {'Decision':<14}")
    print("  " + "-" * 46)

    # The chain (membership AND order) comes from the learned sequence decoder; the presence
    # head is an auxiliary classifier shown for reference (threshold only affects this table).
    active_effects = []
    for e_idx, effect_name in enumerate(SUPPORTED_EFFECTS):
        p = probs[e_idx].item()
        in_chain = effect_name in decoded_names
        if in_chain:
            active_effects.append((effect_name, p))
        status = "★ IN DECODED CHAIN" if in_chain else "  not in chain"
        print(f"  {effect_name:<14} | {p * 100:>8.2f}%    | {status}  (presence head {'on' if p >= args.threshold else 'off'})")
    active_effects.sort(key=lambda e: decoded_names.index(e[0]))  # decoder order, NOT confidence order

    print("\n[2] PREDICTED AUDIO CHAIN SEQUENCE (learned order decoder):")
    if active_effects:
        chain_str = " -> ".join([eff[0] for eff in active_effects])
        print(f"  Audio Chain: [ {chain_str} ]")
    else:
        print("  Audio Chain: [ None (No effects detected above threshold) ]")

    print("\n[3] PREDICTED KNOB PARAMETERS FOR ACTIVE EFFECTS:")
    for effect_name, conf in active_effects:
        print(f"\n  [{effect_name}] (Confidence: {conf * 100:.1f}%):")
        start_idx, end_idx = PARAM_OFFSETS[effect_name]
        param_names = PARAM_SCHEMA[effect_name]
        for p_name, p_norm_tensor in zip(param_names, params[start_idx:end_idx]):
            p_norm = p_norm_tensor.item()
            phys_str = ""
            if effect_name in mappers and p_name in mappers[effect_name]:
                mapper = mappers[effect_name][p_name]
                phys_val = mapper.to_physical(torch.tensor(p_norm)).item()
                unit = getattr(mapper._spec, "unit", "")
                phys_str = f"({phys_val:.2f} {unit})"
            print(f"    • {p_name:<14}: {p_norm:.4f}  {phys_str}")

    if args.export_json:
        import json
        chain_spec = []
        for effect_name, conf in active_effects:
            start_idx, end_idx = PARAM_OFFSETS[effect_name]
            param_names = PARAM_SCHEMA[effect_name]
            step_dict = {"effect": effect_name, "parameters": {}}
            for p_name, p_norm_tensor in zip(param_names, params[start_idx:end_idx]):
                step_dict["parameters"][p_name] = float(p_norm_tensor.item())
            chain_spec.append(step_dict)
        export_path = Path(args.export_json)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        with open(export_path, "w") as f:
            json.dump({"chain": chain_spec, "sequence": [eff[0] for eff in active_effects]}, f, indent=2)
        print(f"\n[OK] Predicted chain exported to JSON: {export_path}")

    print("=" * 70)


if __name__ == "__main__":
    main()
