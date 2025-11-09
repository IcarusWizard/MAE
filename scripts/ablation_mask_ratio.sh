# nohup bash ablation_mask_ratio.sh > ablation_mask_ratio.log 2>&1 &
conda activate mai_hw1
if [ "$CONDA_DEFAULT_ENV" != "mai_hw1" ]; then
    echo "not mai_hw1 env"
    exit 1
fi

python mae_pretrain.py --total_epoch 150 --mask_ratio 0 \
--model_path model/cifar10-mae-pretrain_mask_ratio_0.pt \
--log_path logs/mae-pretrain/mask_ratio_0

python train_classifier.py --total_epoch 50 --pretrained_model_path model/cifar10-mae-pretrain_mask_ratio_0.pt \
--output_model_path model/vit-t-classifier-from_pretrained_mask_ratio_0.pt \
--log_path logs/cls/mask_ratio_0

python train_linearProbe.py --total_epoch 50 --pretrained_model_path model/cifar10-mae-pretrain_mask_ratio_0.pt \
--output_model_path model/vit-t-linearProbe-from_pretrained_mask_ratio_0.pt \
--log_path logs/cls/linearProbe_mask_ratio_0