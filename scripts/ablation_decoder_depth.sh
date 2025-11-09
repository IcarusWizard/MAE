# nohup bash ablation_decoder_depth.sh > ablation_decoder_depth.log 2>&1 &
conda activate mai_hw1
if [ "$CONDA_DEFAULT_ENV" != "mai_hw1" ]; then
    echo "not mai_hw1 env"
    exit 1
fi

python train_linearProbe.py --total_epoch 50 \
--pretrained_model_path model/cifar10-mae-pretrain.pt \
--output_model_path model/vit-t-linearProbe-from_pretrained.pt \
--log_path logs/cls/linearProbe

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

export DECODER_DEPTH=8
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