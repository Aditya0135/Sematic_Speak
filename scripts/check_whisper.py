import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Load Whisper Large v3 on CUDA and optionally transcribe a short clip."
    )
    parser.add_argument("audio", nargs="?", type=Path, help="Audio clip up to 30 seconds")
    args = parser.parse_args()
    if args.audio is not None and not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Submit this check as a Slurm GPU job.")

    model_id = "openai/whisper-large-v3"
    print(f"Loading {model_id} on {torch.cuda.get_device_name(0)}...")
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id, use_safetensors=True
    ).to("cuda").eval()
    print(f"Whisper Large v3 loaded on {model.device}")

    if args.audio is None:
        return

    from torchcodec.decoders import AudioDecoder

    audio = AudioDecoder(args.audio, sample_rate=16000, num_channels=1).get_all_samples()
    waveform = audio.data[0]
    if not 0 < waveform.numel() <= 30 * audio.sample_rate:
        raise SystemExit("Choose a nonempty audio clip up to 30 seconds long.")

    inputs = processor(
        audio=waveform.numpy(),
        sampling_rate=audio.sample_rate,
        return_attention_mask=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        tokens = model.generate(
            input_features=inputs.input_features.to(device=model.device, dtype=model.dtype),
            attention_mask=inputs.attention_mask.to(model.device),
            task="transcribe",
        )

    transcript = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    if not transcript:
        raise SystemExit("Whisper returned an empty transcript. Try a short clip with clear speech.")
    print(transcript)


if __name__ == "__main__":
    main()
