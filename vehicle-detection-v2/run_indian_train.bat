@echo off
cd /d "%~dp0"
python train.py --data-dir data/indian_roads/train --output-dir models/indian_roads --epochs 12 --batch-size 32 --image-size 224
