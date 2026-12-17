"""
examples/generate_dapn_eval_pairs.py
====================================
Generates ground-truth audio pairs using DAPN's exact mathematical DSP equations
for Evaluation 1 (EQ, Compressor, Reverb).

Generates:
1. data/samples/dapn_pair1_eq_comp (EQ -> Compressor)
2. data/samples/dapn_pair2_comp_reverb (Compressor -> Reverb)
3. data/samples/dapn_pair3_full_trinity (EQ -> Compressor -> Reverb)

Each pair outputs:
- <name>_dry.wav
- <name>_wet.wav
- <name>_truth.json (ground-truth chain and parameters for direct comparison)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from common.audio_io import load_audio, save_audio
from common.parameter_mapper import ParameterMapper
from common.config_loader import load_effects_config
from common.audio_types import EffectParameterSpec
from dapn.dapn import DAPN


def get_physical_mappers():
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


def main():
    dapn = DAPN()
    mappers = get_physical_mappers()

    pairs_to_generate = [
        {
            "name": "dapn_pair1_eq_comp",
            "source_dry": "data/samples/test2_dry.wav",
            "description": "EQ -> Compressor (Two core spectral/dynamics effects)",
            "chain": [
                {
                    "effect": "EQ",
                    "parameters": {"frequency": 0.50, "gain": 0.70, "q": 0.45}
                },
                {
                    "effect": "Compressor",
                    "parameters": {"threshold": 0.40, "ratio": 0.55, "attack": 0.20, "release": 0.35, "makeup_gain": 0.25}
                }
            ]
        },
        {
            "name": "dapn_pair2_comp_reverb",
            "source_dry": "data/samples/test3_dry.wav",
            "description": "Compressor -> Reverb (Dynamics into spatial acoustic space)",
            "chain": [
                {
                    "effect": "Compressor",
                    "parameters": {"threshold": 0.45, "ratio": 0.50, "attack": 0.15, "release": 0.40, "makeup_gain": 0.20}
                },
                {
                    "effect": "Reverb",
                    "parameters": {"room_size": 0.55, "damping": 0.35, "wet_mix": 0.35, "dry_mix": 0.75, "decay": 0.45}
                }
            ]
        },
        {
            "name": "dapn_pair3_full_trinity",
            "source_dry": "data/test_audio/clear_test_dry.wav",
            "description": "EQ -> Compressor -> Reverb (The complete 3-effect mixing chain)",
            "chain": [
                {
                    "effect": "EQ",
                    "parameters": {"frequency": 0.60, "gain": 0.65, "q": 0.50}
                },
                {
                    "effect": "Compressor",
                    "parameters": {"threshold": 0.45, "ratio": 0.50, "attack": 0.20, "release": 0.35, "makeup_gain": 0.30}
                },
                {
                    "effect": "Reverb",
                    "parameters": {"room_size": 0.50, "damping": 0.30, "wet_mix": 0.30, "dry_mix": 0.80, "decay": 0.35}
                }
            ]
        }
    ]

    print("=" * 75)
    print(" GENERATING DAPN-RENDERED TEST PAIRS (EQ, COMPRESSOR, REVERB)")
    print("=" * 75)

    out_dir = Path("sample")
    out_dir.mkdir(exist_ok=True)

    for item in pairs_to_generate:
        name = item["name"]
        src_dry = Path(item["source_dry"])
        if not src_dry.exists():
            # Fallback to data/test_audio/clear_test_dry.wav if source doesn't exist
            src_dry = Path("data/test_audio/clear_test_dry.wav")

        print(f"\nProcessing [{name}] ({item['description']})...")
        print(f"  Input Dry File : {src_dry}")

        dry_audio, sr = load_audio(src_dry, target_sample_rate=44100, target_channels=1)

        # Standardize duration to max 10.0s for clean testing
        max_samples = 44100 * 10
        if dry_audio.shape[-1] > max_samples:
            dry_audio = dry_audio[..., :max_samples]

        # Render wet audio through DAPN
        chain_spec = item["chain"]
        wet_audio = dapn.process(dry_audio, {"chain": chain_spec})

        # Save dry and wet audio
        dry_out = out_dir / f"{name}_dry.wav"
        wet_out = out_dir / f"{name}_wet.wav"
        truth_out = out_dir / f"{name}_truth.json"

        save_audio(dry_audio, dry_out, sample_rate=44100)
        save_audio(wet_audio, wet_out, sample_rate=44100)

        # Build detailed truth JSON with both normalized and physical values
        truth_data = {
            "name": name,
            "description": item["description"],
            "sample_rate": 44100,
            "duration_seconds": float(dry_audio.shape[-1]) / 44100.0,
            "dry_audio": str(dry_out),
            "wet_audio": str(wet_out),
            "chain_sequence": [step["effect"] for step in chain_spec],
            "chain": []
        }

        for step in chain_spec:
            eff = step["effect"]
            step_dict = {"effect": eff, "parameters_normalized": {}, "parameters_physical": {}}
            for p_name, p_val in step["parameters"].items():
                step_dict["parameters_normalized"][p_name] = p_val
                mapper = mappers.get(eff, {}).get(p_name)
                if mapper:
                    phys = mapper.to_physical(torch.tensor(p_val)).item()
                    unit = getattr(mapper._spec, "unit", "")
                    step_dict["parameters_physical"][p_name] = f"{phys:.3f} {unit}".strip()
                else:
                    step_dict["parameters_physical"][p_name] = str(p_val)
            truth_data["chain"].append(step_dict)

        with open(truth_out, "w") as f:
            json.dump(truth_data, f, indent=2)

        print(f"  ✓ Saved Dry   : {dry_out}")
        print(f"  ✓ Saved Wet   : {wet_out}")
        print(f"  ✓ Saved Truth : {truth_out}")

    print("\n" + "=" * 75)
    print(" ALL 3 DAPN EVALUATION PAIRS GENERATED SUCCESSFULLY!")
    print("=" * 75)


if __name__ == "__main__":
    main()
