#!/bin/bash
# Multi prediction lengths test for Weather forecasting (48, 96, 144, 192)
# Default: Not a dev run
dev_run=false

# Check if "--dev" flag is passed
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --dev) dev_run=true ;;  # Set dev_run to true if --dev flag is present
    esac
    shift
done

# Optimize for single GPU
export MAX_JOBS=4
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDA_ARCH_LIST="8.0"
export CUDA_VISIBLE_DEVICES="0"

# CUDA Memory and Performance Optimizations
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

seeds=(2021)
dataset="Weather"

# Prediction lengths to test
pred_lengths=(48 96 144 192)

# Common parameters
seq_len=768
xlstm_dropout=0.25
lr=0.001
batch_size=64
init_token=2
xlstm_embedding_dim=256
slstm_num_heads=8
slstm_conv1d_kernel_size=0
xlstm_num_blocks=1
gamma=0.98
cosine_epochs=15
warmup_epochs=5
constant_gamma_epochs=2

echo "================================================"
echo "Starting Weather Forecasting with Multiple Prediction Lengths"
echo "Testing pred_len: ${pred_lengths[@]}"
echo "Epochs: 50 per prediction length"
echo "================================================"

for pred_len in "${pred_lengths[@]}"; do
    echo ""
    echo "🚀 Starting training for pred_len=${pred_len}"
    echo "================================================"
    
    for seed in "${seeds[@]}"; do
        # Set CUDA optimizations
        python3 /home/minghao/workspace/climate_rebuttal/xLSTM-Mixer-main/set_cuda_optimizations.py
        
        echo "Training: pred_len=${pred_len}, seed=${seed}"
        
        python3 -m xlstm_mixer fit+test \
            --data ForecastingTSLibDataModule \
            --data.dataset_name $dataset \
            --data.root_path /home/minghao/workspace/climate_rebuttal/xLSTM-Mixer-main \
            --optimizer.lr $lr \
            --data.seq_len $seq_len \
            --data.pred_len $pred_len \
            --data.label_len 0 \
            --data.batch_size $batch_size \
            --data.num_workers 2 \
            --data.persistent_workers true \
            --model LongTermForecastingExp \
            --model.criterion torch.nn.L1Loss \
            --model.architecture xLSTMMixer  \
            --model.architecture.num_mem_tokens $init_token \
            --model.architecture.xlstm_num_heads $slstm_num_heads \
            --model.architecture.xlstm_num_blocks $xlstm_num_blocks \
            --model.architecture.xlstm_embedding_dim $xlstm_embedding_dim \
            --model.architecture.xlstm_conv1d_kernel_size $slstm_conv1d_kernel_size \
            --model.architecture.xlstm_dropout $xlstm_dropout \
            --optimizer.lr $lr \
            --lr_scheduler.constant_gamma_epochs $constant_gamma_epochs \
            --lr_scheduler.gamma $gamma \
            --lr_scheduler.cosine_epochs $cosine_epochs \
            --lr_scheduler.warmup_epochs $warmup_epochs \
            --trainer.logger.name "${dataset}_xlstm-mixer_${pred_len}_$seed" \
            --trainer.logger.project xlstm-mixer \
            --trainer.max_epochs 50 \
            --trainer.devices 1 \
            --trainer.accelerator gpu \
            --trainer.precision bf16-mixed \
            --seed_everything $seed \
            --trainer.fast_dev_run $dev_run
        
        echo "✅ Completed pred_len=${pred_len}, seed=${seed}"
        echo "================================================"
    done
    
    echo "✅ Finished all seeds for pred_len=${pred_len}"
    echo ""
done

echo "🎉 All prediction lengths completed!"
echo "Results available for pred_len: ${pred_lengths[@]}"