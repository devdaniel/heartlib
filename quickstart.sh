# Install utils
apt-get update && apt-get install git tig vim btop

# Install Runpodctl for file transfers
wget --quiet --show-progress https://github.com/Run-Pod/runpodctl/releases/download/v1.14.3/runpodctl-linux-amd64 -O runpodctl && chmod +x runpodctl && sudo cp runpodctl /usr/bin/runpodctl

# Install hf cli
curl -LsSf https://hf.co/cli/install.sh | bash

# Install HeartMuLa models from HuggingFace
hf download --local-dir './ckpt' 'HeartMuLa/HeartMuLaGen'
hf download --local-dir './ckpt/HeartMuLa-oss-3B' 'HeartMuLa/HeartMuLa-RL-oss-3B-20260123'
hf download --local-dir './ckpt/HeartCodec-oss' 'HeartMuLa/HeartCodec-oss-20260123'
hf download --local-dir './ckpt/HeartTranscriptor-oss' 'HeartMuLa/HeartTranscriptor-oss'

# Create a python venv
python -m venv .venv
source .venv/bin/activate

# Install deps
pip install -e .
pip install demucs

# Create directories
mkdir -p ./data/loratag/train_tokenized # Extract tokenized samples here
mkdir -p ./outputs/lora_loratag

# Prepare dataset (example)
# python examples/prepare_lora_dataset.py --source_dir ./data/loratag/train_source --tag loratag --output_dir ./data/loratag/train --transcriptor_model_path ./ckpt

# Tokenize dataset (example)
# python scripts/preprocess_data.py --input_dir ./data/loratag/train --output_dir ./data/loratag/train_tokenized --checkpoint_dir ./ckpt

# Train LoRA (example)
# python examples/train_lora.py --model_path ./ckpt/HeartMuLa-oss-3B --data_dir ./data/loratag/train_tokenized --output_dir ./outputs/lora_loratag --use_pretokenized --lora_rank 64 --lora_alpha 128 --lora_target_modules q_proj k_proj v_proj output_proj --finetune_decoder --batch_size 1 --gradient_accumulation_steps 8 --learning_rate 5e-5 --warmup_steps 50 --max_audio_frames 3000 --save_every 2 --decoder_chunk_size 32 --codebook_loss_weights 1 2 2 2 2 2 2 2 --epochs 20

# ---

# Test basic usage
# python ./examples/run_music_generation.py --model_path=./ckpt --version="3B" --compile --compile_mode max-autotune

# Test accelerated generation (torch.compile)
# python ./examples/run_music_generation.py --model_path=./ckpt --version="3B" --save_path ./assets/output-accel.mp3 --compile --compile_mode max-autotune

# Test temperature scheduler
# python ./examples/run_music_generation.py --model_path=./ckpt --version="3B" --save_path ./assets/output-temperature.mp3 --temp_start 0.7 --temp_end 0.4
