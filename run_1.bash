export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python train.py \
    --train_dir data/resplited_train \
    --test_dir data/test \
    --val_dir data/resplited_val \
    --model timm/seresnextaa101d_32x8d \
    --head 1_FC \
    --rs Random_Resized_Crop \
    --bs 128 \
    --lr 0.0001 \
    --epochs 50 \
    --save_dir experiments/exp1 \
    --gpu_ids 0,1,2,3,4,5,6,7 \
    --aug \
    --use_randaug \
    --early_stopping 5 \
    --amp \
    --input_size 384 \
    --use_mixup \
    --optimizer AdamW