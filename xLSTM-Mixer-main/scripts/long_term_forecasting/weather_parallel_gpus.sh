#!/bin/bash
# Parallel GPU training for Weather forecasting with different prediction lengths
# Each prediction length runs on a different GPU simultaneously

# Default: Not a dev run
dev_run=false

# Check if "--dev" flag is passed
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --dev) dev_run=true ;;  # Set dev_run to true if --dev flag is present
    esac
    shift
done

# CUDA Memory and Performance Optimizations (global)
export MAX_JOBS=4
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDA_ARCH_LIST="8.0"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

seeds=(2021)
dataset="Weather"

# Prediction lengths to test with assigned GPUs
declare -A pred_len_gpu_map
pred_len_gpu_map[48]=0
pred_len_gpu_map[96]=1
pred_len_gpu_map[144]=2
pred_len_gpu_map[192]=3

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
echo "Starting Parallel Weather Forecasting on Multiple GPUs"
echo "GPU 0: pred_len=48"
echo "GPU 1: pred_len=96" 
echo "GPU 2: pred_len=144"
echo "GPU 3: pred_len=192"
echo "Epochs: 50 per prediction length"
echo "================================================"

# Function to run training on specific GPU
run_training() {
    local pred_len=$1
    local gpu_id=$2
    local seed=$3
    
    echo "🚀 Starting training on GPU ${gpu_id} for pred_len=${pred_len}"
    
    # Set GPU for this process
    export CUDA_VISIBLE_DEVICES="$gpu_id"
    
    # Set CUDA optimizations
    python3 /home/minghao/workspace/climate_rebuttal/xLSTM-Mixer-main/set_cuda_optimizations.py
    
    # Run training with output to separate log file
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
        --trainer.fast_dev_run $dev_run 2>&1 | tee "weather_pred${pred_len}_gpu${gpu_id}.log"
    
    echo "✅ Completed GPU ${gpu_id}: pred_len=${pred_len}, seed=${seed}"
}

# Start all training jobs in parallel
pids=()
for pred_len in "${!pred_len_gpu_map[@]}"; do
    gpu_id=${pred_len_gpu_map[$pred_len]}
    for seed in "${seeds[@]}"; do
        run_training $pred_len $gpu_id $seed &
        pids+=($!)
        sleep 5  # Small delay to avoid initialization conflicts
    done
done

echo ""
echo "🔄 All training jobs started in parallel..."
echo "PIDs: ${pids[@]}"
echo ""

# Wait for all background jobs to complete
for pid in "${pids[@]}"; do
    wait $pid
    echo "Process $pid completed"
done

echo ""
echo "🎉 All parallel training jobs completed!"
echo "Results available in:"
echo "  - weather_pred48_gpu0.log"
echo "  - weather_pred96_gpu1.log" 
echo "  - weather_pred144_gpu2.log"
echo "  - weather_pred192_gpu3.log"

# Extract final results summary
echo ""
echo "📊 FINAL RESULTS SUMMARY:"
echo "================================================"

for pred_len in 48 96 144 192; do
    gpu_id=${pred_len_gpu_map[$pred_len]}
    log_file="weather_pred${pred_len}_gpu${gpu_id}.log"
    
    if [[ -f "$log_file" ]]; then
        echo "pred_len=${pred_len} (GPU ${gpu_id}):"
        # Extract final test metrics
        final_test=$(tail -20 "$log_file" | grep -E "(test/|Testing)" | tail -3)
        echo "$final_test"
        echo "---"
    else
        echo "pred_len=${pred_len} (GPU ${gpu_id}): Log file not found"
        echo "---"
    fi
done

echo "================================================"