# Visible-Infrared Person Re-Identification via Coupled Channel Destylization and Spatial Refinement
## Prepare Dataset
Download the datasets ([SYSU-MM01](https://github.com/wuancong/SYSU-MM01), [RegDB](https://gitcode.com/Premium-Resources/47a2b) , [LLCM](https://github.com/ZYK100/LLCM)), and then unzip them to your_dataset_dir.
## Training
Train a model on SYSU-MM01 or LLCM dataset by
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
- `--dataset`：which dataset "sysu", "regdb" or "llcm".
- `--gpu`：which gpu to run.
- `--img_h`: the height of input images.
- `--img_w`: the width of input images.
## Evaluation
Test a model on SYSU-MM01 or RegDB dataset by
```bash
python test.py --mode all --resume 'model_path' --gpu 0 --dataset sysu --img_h 384 --img_w 192 --trial 10 
```
- `--dataset`：which dataset "sysu", "regdb" or "llcm".
- `--mode`："all" or "indoor" all search or indoor search (only for sysu dataset).
- `--trial`：testing trial (only for RegDB dataset).
- `--resume`：the saved model path.
- `--img_h`: the height of input images.
- `--img_w`: the width of input images.
