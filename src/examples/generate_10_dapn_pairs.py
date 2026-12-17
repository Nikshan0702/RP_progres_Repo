"""
examples/generate_10_dapn_pairs.py
==================================
Generates 10 ground-truth audio test pairs using DAPN's exact mathematical DSP equations
focused on the 3 core mixing effects: EQ, Compressor, Reverb.

Outputs:
  data/samples/test1_dry.wav, data/samples/test1_wet.wav, data/samples/test1_truth.json
  ... up to test10!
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

    # 10 diverse test configurations covering all combinations of EQ, Compressor, Reverb
    configs = [
        {
            "id": "test1",
            "source_dry": "data/test_audio/clear_test_dry.wav",
            "description": "EQ Only (Mid-frequency presence boost)",
            "chain": [
                {"effect": "EQ", "parameters": {"frequency": 0.55, "gain": 0.70, "q": 0.50}}
            ]
        },
        {
            "id": "test2",
            "source_dry": "data/samples/test2_dry.wav",
            "description": "Compressor Only (Dynamic range punch & leveling)",
            "chain": [
                {"effect": "Compressor", "parameters": {"threshold": 0.40, "ratio": 0.55, "attack": 0.20, "release": 0.35, "makeup_gain": 0.25}}
            ]
        },
        {
            "id": "test3",
            "source_dry": "data/samples/test3_dry.wav",
            "description": "Reverb Only (Acoustic room space & decay)",
            "chain": [
                {"effect": "Reverb", "parameters": {"room_size": 0.60, "damping": 0.30, "wet_mix": 0.40, "dry_mix": 0.70, "decay": 0.45}}
            ]
        },
        {
            "id": "test4",
            "source_dry": "data/samples/test4_dry.wav",
            "description": "EQ -> Compressor (Tone shaping into dynamic glue)",
            "chain": [
                {"effect": "EQ", "parameters": {"frequency": 0.45, "gain": 0.65, "q": 0.40}},
                {"effect": "Compressor", "parameters": {"threshold": 0.45, "ratio": 0.50, "attack": 0.15, "release": 0.40, "makeup_gain": 0.30}}
            ]
        },
        {
            "id": "test5",
            "source_dry": "data/test_audio/test1_dry.wav",
            "description": "Compressor -> EQ (Controlled dynamics then high-presence boost)",
            "chain": [
                {"effect": "Compressor", "parameters": {"threshold": 0.35, "ratio": 0.60, "attack": 0.25, "release": 0.30, "makeup_gain": 0.20}},
                {"effect": "EQ", "parameters": {"frequency": 0.70, "gain": 0.75, "q": 0.55}}
            ]
        },
        {
            "id": "test6",
            "source_dry": "data/test_audio/eq_comp_reverb_dry.wav",
            "description": "Compressor -> Reverb (Tamed dynamics into ambient space)",
            "chain": [
                {"effect": "Compressor", "parameters": {"threshold": 0.50, "ratio": 0.45, "attack": 0.20, "release": 0.35, "makeup_gain": 0.25}},
                {"effect": "Reverb", "parameters": {"room_size": 0.45, "damping": 0.40, "wet_mix": 0.35, "dry_mix": 0.75, "decay": 0.40}}
            ]
        },
        {
            "id": "test7",
            "source_dry": "data/test_audio/rl_test_dry.wav",
            "description": "EQ -> Reverb (Frequency-tailored reverberation)",
            "chain": [
                {"effect": "EQ", "parameters": {"frequency": 0.65, "gain": 0.60, "q": 0.50}},
                {"effect": "Reverb", "parameters": {"room_size": 0.70, "damping": 0.25, "wet_mix": 0.45, "dry_mix": 0.65, "decay": 0.55}}
            ]
        },
        {
            "id": "test8",
            "source_dry": "data/test_audio/clear_test_dry.wav",
            "description": "EQ -> Compressor -> Reverb (Classic 3-stage studio mastering chain)",
            "chain": [
                {"effect": "EQ", "parameters": {"frequency": 0.55, "gain": 0.65, "q": 0.50}},
                {"effect": "Compressor", "parameters": {"threshold": 0.40, "ratio": 0.50, "attack": 0.20, "release": 0.35, "makeup_gain": 0.25}},
                {"effect": "Reverb", "parameters": {"room_size": 0.50, "damping": 0.30, "wet_mix": 0.30, "dry_mix": 0.80, "decay": 0.35}}
            ]
        },
        {
            "id": "test9",
            "source_dry": "data/samples/test2_dry.wav",
            "description": "Compressor -> EQ -> Reverb (Vocal Polish chain: leveled dynamics, presence EQ, room decay)",
            "chain": [
                {"effect": "Compressor", "parameters": {"threshold": 0.45, "ratio": 0.55, "attack": 0.15, "release": 0.40, "makeup_gain": 0.30}},
                {"effect": "EQ", "parameters": {"frequency": 0.70, "gain": 0.65, "q": 0.50}},
                {"effect": "Reverb", "parameters": {"room_size": 0.40, "damping": 0.30, "wet_mix": 0.25, "dry_mix": 0.85, "decay": 0.25}}
            ]
        },
        {
            "id": "test10",
            "source_dry": "data/samples/test3_dry.wav",
            "description": "EQ -> Compressor -> Reverb (Aggressive punch & spacious hall)",
            "chain": [
                {"effect": "EQ", "parameters": {"frequency": 0.40, "gain": 0.70, "q": 0.60}},
                {"effect": "Compressor", "parameters": {"threshold": 0.30, "ratio": 0.65, "attack": 0.10, "release": 0.25, "makeup_gain": 0.35}},
                {"effect": "Reverb", "parameters": {"room_size": 0.65, "damping": 0.20, "wet_mix": 0.40, "dry_mix": 0.70, "decay": 0.50}}
            ]
        }
    ]

    out_dir = Path("sample")
    out_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print(" GENERATING 10 GROUND-TRUTH DAPN AUDIO PAIRS (test1 .. test10)")
    print("=" * 80)

    for item in configs:
        tid = item["id"]
        src = Path(item["source_dry"])
        if not src.exists():
            src = Path("data/test_audio/clear_test_dry.wav")

        dry_audio, sr = load_audio(src, target_sample_rate=44100, target_channels=1)

        # Standardize duration to 10 seconds max
        max_samples = 44100 * 10
        if dry_audio.shape[-1] > max_samples:
            dry_audio = dry_audio[..., :max_samples]

        # Apply exact DAPN DSP chain
        chain_spec = item["chain"]
        wet_audio = dapn.process(dry_audio, {"chain": chain_spec})

        # Save files
        dry_out = out_dir / f"{tid}_dry.wav"
        wet_out = out_dir / f"{tid}_wet.wav"
        truth_out = out_dir / f"{tid}_truth.json"

        save_audio(dry_audio, dry_out, sample_rate=44100)
        save_audio(wet_audio, wet_out, sample_rate=44100)

        truth_data = {
            "id": tid,
            "description": item["description"],
            "sample_rate": 44100,
            "duration_seconds": float(dry_audio.shape[-1]) / 44100.0,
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

        chain_str = " -> ".join([s["effect"] for s in chain_spec])
        print(f"[{tid}] {chain_str:<32} | Saved: {dry_out.name}, {wet_out.name}, {truth_out.name}")

    print("=" * 80)
    print(" ALL 10 PAIRS GENERATED IN data/samples/ WITH FULL TRUTH JSON METADATA!")
    print("=" * 80)


if __name__ == "__main__":
    main()
