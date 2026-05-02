# train_prune_vosk.py
# Fine-tunes and prunes a Vosk Hindi speech recognition model for edge deployment.

import os
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "hindi_speech"
BASE_MODEL_DIR = BASE_DIR / "models" / "vosk-model-large-hi-0.12"
OUTPUT_MODEL_DIR = BASE_DIR / "models" / "vosk-model-small-hi-0.22-pruned"
KALDI_ROOT = Path(os.environ.get("KALDI_ROOT", "/opt/kaldi"))


def run_command(command, cwd=None):
    print(f"Running: {' '.join(command)}")
    result = subprocess.run(command, cwd=cwd, check=True)
    return result


def prepare_data():
    """Prepare Kaldi-style data directories from the Hindi speech dataset."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    train_dir = BASE_DIR / "kaldi_data" / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    wav_scp = train_dir / "wav.scp"
    text = train_dir / "text"
    utt2spk = train_dir / "utt2spk"
    spk2utt = train_dir / "spk2utt"

    with wav_scp.open("w", encoding="utf-8") as wav_f, text.open("w", encoding="utf-8") as text_f, utt2spk.open("w", encoding="utf-8") as utt2spk_f:
        for root, _, files in os.walk(DATA_DIR):
            for file in sorted(files):
                if file.endswith(".wav"):
                    audio_path = Path(root) / file
                    transcript_path = audio_path.with_suffix(".txt")
                    if not transcript_path.exists():
                        continue

                    utt_id = audio_path.stem
                    speaker = utt_id.split("_")[0]

                    wav_f.write(f"{utt_id} {audio_path}\n")
                    with transcript_path.open("r", encoding="utf-8") as t:
                        transcript = t.read().strip()
                    text_f.write(f"{utt_id} {transcript}\n")
                    utt2spk_f.write(f"{utt_id} {speaker}\n")

    with spk2utt.open("w", encoding="utf-8") as spk2utt_f:
        speakers = {}
        with utt2spk.open("r", encoding="utf-8") as f:
            for line in f:
                utt_id, speaker = line.strip().split()
                speakers.setdefault(speaker, []).append(utt_id)
        for speaker, utts in speakers.items():
            spk2utt_f.write(f"{speaker} {' '.join(utts)}\n")

    print(f"Prepared Kaldi training data in {train_dir}")
    return train_dir


def build_vosk_training_pipeline():
    """Run the Vosk/Kaldi training pipeline to fine-tune the acoustic model."""
    if not KALDI_ROOT.exists():
        raise EnvironmentError("KALDI_ROOT is not set or Kaldi is not installed.")

    recipe_dir = BASE_DIR / "kaldi_recipe"
    recipe_dir.mkdir(parents=True, exist_ok=True)

    print("Starting Vosk fine-tuning pipeline using Kaldi scripts...")
    train_dir = prepare_data()

    # Example Kaldi recipe commands for model adaptation. Replace with the actual recipe if available.
    if not (KALDI_ROOT / "egs" / "wsj" / "s5" / "run.sh").exists():
        print("Warning: Expected Kaldi WSJ recipe not found. Make sure Kaldi is installed and the WSJ recipe is available.")

    # Prepare language data and features
    lang_dir = recipe_dir / "data" / "lang"
    lang_dir.mkdir(parents=True, exist_ok=True)

    # These commands are placeholders and are intended to be run in a Kaldi-compatible environment.
    commands = [
        ["bash", "-lc", f"cd {KALDI_ROOT}/egs/wsj/s5 && ./utils/prepare_lang.sh {train_dir} '<UNK>' {recipe_dir}/data/local/lang {lang_dir}"],
        ["bash", "-lc", f"cd {KALDI_ROOT}/egs/wsj/s5 && ./steps/make_mfcc.sh --nj 4 --cmd run.pl {train_dir} {recipe_dir}/log {recipe_dir}/mfcc"],
        ["bash", "-lc", f"cd {KALDI_ROOT}/egs/wsj/s5 && ./steps/train_lda_mllt.sh --cmd run.pl 4 {train_dir} {lang_dir} {recipe_dir}/exp/tri4a"],
    ]

    for cmd in commands:
        run_command(cmd)

    print("Vosk fine-tuning pipeline completed.")
    return recipe_dir / "exp" / "tri4a"


def prune_vosk_model(fine_tuned_model_dir: Path):
    """Create a pruned Vosk model from the fine-tuned acoustic model."""
    if not fine_tuned_model_dir.exists():
        raise FileNotFoundError(f"Fine-tuned model directory not found: {fine_tuned_model_dir}")

    if OUTPUT_MODEL_DIR.exists():
        shutil.rmtree(OUTPUT_MODEL_DIR)
    OUTPUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Copy only necessary runtime files into the pruned model package.
    runtime_files = [
        "final.mdl",
        "HCLG.fst",
        "words.txt",
        "phones.txt",
        "am/info.txt",
        "conf/lang.conf",
    ]

    for rel_path in runtime_files:
        source = fine_tuned_model_dir / rel_path
        destination = OUTPUT_MODEL_DIR / rel_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            shutil.copy2(source, destination)
        else:
            print(f"Warning: Expected runtime file not found: {source}")

    # Remove nonessential directories to save space
    for candidate in ["frames", "dump", "egs", "cache", "exp", "graph", "ivector"]:
        target = OUTPUT_MODEL_DIR / candidate
        if target.exists():
            shutil.rmtree(target)

    print(f"Pruned Vosk model created at {OUTPUT_MODEL_DIR}")
    return OUTPUT_MODEL_DIR


def main():
    print("Vosk fine-tuning and pruning pipeline starting...")
    if not BASE_MODEL_DIR.exists():
        raise FileNotFoundError(f"Base model directory not found: {BASE_MODEL_DIR}")

    # The script assumes a larger base model is available for adaptation.
    # This enables pruning and fine-tuning on a larger acoustic base before generating a compact deployment model.
    fine_tuned_model_dir = build_vosk_training_pipeline()
    pruned_model_dir = prune_vosk_model(fine_tuned_model_dir)

    print(f"Fine-tuned and pruned Vosk model is available at: {pruned_model_dir}")
    print("Use the pruned model path in your inference service to reduce memory and disk footprint.")


if __name__ == "__main__":
    main()
