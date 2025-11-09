# nohup bash ablation_dropout.sh > ablation_dropout.log 2>&1 &
conda activate mai_hw1
if [ "$CONDA_DEFAULT_ENV" != "mai_hw1" ]; then
    echo "not mai_hw1 env"
    exit 1
fi

# python train_classifier.py --total_epoch 50 --dropout 0.1 \
# --output_model_path model/vit-t-classifier-from_scratch_dropout_10percent.pt \
# --log_path logs/cls/dropout_10percent

python train_classifier.py --total_epoch 50 --dropout 0.3 \
--output_model_path model/vit-t-classifier-from_scratch_dropout_30percent.pt \
--log_path logs/cls/dropout_30percent