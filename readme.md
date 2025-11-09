### Create environment and install packages
CUDA version: 12.4

cuDNN version: 90100
```
conda create -n mai_hw1 python=3.11 -y
conda activate mai_hw1
pip install -r requirements.txt
```

### Run
```bash
# pretrained with mae
python mae_pretrain.py --total_epoch 150 \
--model_path cifar10-mae-pretrain.pt

# train classifier from scratch
python train_classifier.py --total_epoch 50

# train classifier from pretrained model
python train_classifier.py --pretrained_model_path cifar10-mae-pretrain.pt --output_model_path vit-t-classifier-from_pretrained.pt

# linear prob from pretrained model
python train_linearProbe.py --total_epoch 50 \
--pretrained_model_path model/cifar10-mae-pretrain.pt \
--output_model_path model/vit-t-linearProbe-from_pretrained.pt \
--log_path logs/cls/linearProbe

# ablation study on mask token
export DECODER_DEPTH=2
python mae_pretrain.py --total_epoch 150 \
--decoder_depth $DECODER_DEPTH \
--model_path model/cifar10-mae-pretrain_decoder_depth_$DECODER_DEPTH.pt \
--log_path logs/mae-pretrain/decoder_depth_$DECODER_DEPTH

python train_classifier.py --total_epoch 50 \
--pretrained_model_path model/cifar10-mae-pretrain_decoder_depth_$DECODER_DEPTH.pt \
--output_model_path model/vit-t-classifier-from_pretrained_decoder_depth_$DECODER_DEPTH.pt \
--log_path logs/cls/decoder_depth_$DECODER_DEPTH

python train_linearProbe.py --total_epoch 50 \
--pretrained_model_path model/cifar10-mae-pretrain_decoder_depth_$DECODER_DEPTH.pt \
--output_model_path model/vit-t-linearProbe-from_pretrained_decoder_depth_$DECODER_DEPTH.pt \
--log_path logs/cls/linearProbe_decoder_depth_$DECODER_DEPTH

# ablation study on decoder depth
python mae_pretrain.py --total_epoch 150 \
--mask_ratio 0 \
--model_path model/cifar10-mae-pretrain_mask_ratio_0.pt \
--log_path logs/mae-pretrain/mask_ratio_0

python train_classifier.py --total_epoch 50 \
--pretrained_model_path model/cifar10-mae-pretrain_mask_ratio_0.pt \
--output_model_path model/vit-t-classifier-from_pretrained_mask_ratio_0.pt \
--log_path logs/cls/mask_ratio_0

python train_linearProbe.py --total_epoch 50 \
--pretrained_model_path model/cifar10-mae-pretrain_mask_ratio_0.pt \
--output_model_path model/vit-t-linearProbe-from_pretrained_mask_ratio_0.pt \
--log_path logs/cls/linearProbe_mask_ratio_0

# ablation study on dropout
python train_classifier.py --total_epoch 50 --dropout 0.1 \
--output_model_path model/vit-t-classifier-from_scratch_dropout_10percent.pt \
--log_path logs/cls/dropout_10percent

python train_classifier.py --total_epoch 50 --dropout 0.3 \
--output_model_path model/vit-t-classifier-from_scratch_dropout_30percent.pt \
--log_path logs/cls/dropout_30percent
```

See logs by `tensorboard --logdir log_path`

Visualize results using `visualize_result.ipynb`