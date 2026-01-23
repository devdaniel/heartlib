apt-get update && apt-get install git tig
curl -LsSf https://hf.co/cli/install.sh | bash

# python -m venv .venv
# source .venv/bin/activate

pip install -e .
hf download --local-dir './ckpt' 'HeartMuLa/HeartMuLaGen'
hf download --local-dir './ckpt/HeartMuLa-oss-3B' 'HeartMuLa/HeartMuLa-oss-3B'
hf download --local-dir './ckpt/HeartCodec-oss' 'HeartMuLa/HeartCodec-oss'

# Test basic usage
# python ./examples/run_music_generation.py --model_path=./ckpt --version="3B" --compile --compile_mode max-autotune

# Test accelerated generation (torch.compile)
# python ./examples/run_music_generation.py --model_path=./ckpt --version="3B" --save_path ./assets/output-accel.mp3 --compile --compile_mode max-autotune

# Test temperature scheduler
# python ./examples/run_music_generation.py --model_path=./ckpt --version="3B" --save_path ./assets/output-temperature.mp3 --temp_start 0.7 --temp_end 0.4

