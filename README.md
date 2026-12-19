# Visible-Infrared Person Re-Identification via Coupled Channel Destylization and Spatial Refinement
## Prepare Dataset
Download the datasets ([SYSU-MM01](https://github.com/wuancong/SYSU-MM01), [RegDB](https://gitcode.com/Premium-Resources/47a2b) , [LLCM](https://github.com/ZYK100/LLCM)), and then unzip them to your_dataset_dir.
## Training
Train a model on SYSU-MM01 dataset by
```bash
python train.py --dataset sysu --gpu 0 --img_h 384 --img_w 192
```
Train a model on RegDB dataset by
```bash
for trial in {1..10}
do
    python train.py --dataset regdb --gpu 0 \
        --trial $trial \
        --img_h 384 --img_w 192 || break
done
```
Train a model on LLCM dataset by
```bash
python train.py --dataset llcm --gpu 0 --img_h 384 --img_w 192
```
- `--dataset`：which dataset "sysu", "regdb" or "llcm".
- `--gpu`：which gpu to run.
- `--img_h` / `--img_w`: the height or width of input images.
  - C2DSR*: 288 × 144.
  - C2DSR: 384 × 192.
- `--trial`: Trial index for RegDB (1–10).
## Evaluation
Test a model on SYSU-MM01 dataset by
```bash
python test.py --dataset sysu --resume 'model_path' --gpu 0 --img_h 384 --img_w 192 --mode all 
```
Test a model on RegDB dataset by
```bash
python test.py --dataset regdb --gpu 0 --img_h 384 --img_w 192 --tvsearch 0 
```
Test a model on llcm dataset by
```bash
python test.py --dataset llcm --resume 'model_path' --gpu 0 --img_h 384 --img_w 192 --tvsearch 0 
```
- `--dataset`：which dataset "sysu", "regdb" or "llcm".
- `--gpu`：which gpu to run.
- `--resume`：Checkpoint filename or absolute path for SYSU-MM01 and LLCM evaluation.
- `--img_h` / `--img_w`: the height or width of input images.
  - C2DSR*: 288 × 144.
  - C2DSR: 384 × 192.
- `--mode`: Search mode for SYSU-MM01 (`all` or `indoor`).
- `--tvsearch`: Retrieval direction for RegDB and LLCM (`0`: VIS-to-IR; `1`: IR-to-VIS).
  
For SYSU-MM01, prepare the preprocessed training images at the corresponding input resolution before training.
