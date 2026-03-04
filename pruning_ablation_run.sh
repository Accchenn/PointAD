#!/bin/bash

# ============================================
# 剪枝策略消融实验脚本
# 测试不同剪枝方法 (fastv, hiprune, random, none) 在不同保留比例下的效果
# ============================================

export CUDA_VISIBLE_DEVICES=6

# 配置
DATA_PATH="data/mvtec_3d_anomaly_detection"
EXP_DIR="exps_9_12_4_mv9_mvtec_3d_336_4"
RESULTS_BASE="./results_pruning_ablation"

# 要测试的物体类别
OBJECTS=("cookie" "carrot" "dowel")

# 要测试的剪枝方法
PRUNING_METHODS=("fastv" "hiprune" "random")

# 要测试的保留比例
KEEP_RATES=(0.33 0.66 1.0)

# 基础参数
COMMON_BASE_ARGS="--dataset mvtec_pc_3d_rgb --data_path ${DATA_PATH} --features_list 24 --image_size 336 --depth 9 --n_ctx 12 --t_n_ctx 4 --dpam_layer 6 --trigger_layer 12 --grid_size 24"

# 创建基础结果目录
mkdir -p ${RESULTS_BASE}

# 记录实验配置
echo "========================================" > ${RESULTS_BASE}/experiment_config.txt
echo "剪枝策略消融实验配置" >> ${RESULTS_BASE}/experiment_config.txt
echo "开始时间: $(date)" >> ${RESULTS_BASE}/experiment_config.txt
echo "========================================" >> ${RESULTS_BASE}/experiment_config.txt
echo "" >> ${RESULTS_BASE}/experiment_config.txt
echo "测试类别: ${OBJECTS[@]}" >> ${RESULTS_BASE}/experiment_config.txt
echo "剪枝方法: ${PRUNING_METHODS[@]}" >> ${RESULTS_BASE}/experiment_config.txt
echo "保留比例: ${KEEP_RATES[@]}" >> ${RESULTS_BASE}/experiment_config.txt
echo "" >> ${RESULTS_BASE}/experiment_config.txt

# 实验计数器
TOTAL_EXPERIMENTS=$((${#OBJECTS[@]} * ${#PRUNING_METHODS[@]} * ${#KEEP_RATES[@]}))
CURRENT_EXP=0

echo "总共需要运行 ${TOTAL_EXPERIMENTS} 个实验"
echo "========================================"

# 遍历所有配置
for OBJ in "${OBJECTS[@]}"; do
    CHECKPOINT="./${EXP_DIR}/${OBJ}/epoch_15.pth"
    
    # 检查检查点是否存在
    if [ ! -f "${CHECKPOINT}" ]; then
        echo "警告: 检查点不存在: ${CHECKPOINT}，跳过类别 ${OBJ}"
        continue
    fi
    
    echo ""
    echo "========================================"
    echo "开始测试类别: ${OBJ}"
    echo "========================================"
    
    for METHOD in "${PRUNING_METHODS[@]}"; do
        for RATE in "${KEEP_RATES[@]}"; do
            CURRENT_EXP=$((CURRENT_EXP + 1))
            
            # 格式化保留比例用于路径 (0.33 -> 033)
            RATE_STR=$(echo "${RATE}" | sed 's/\.//')
            
            # 构建保存路径: results_pruning_ablation/{obj}/{method}_keep{rate}/
            SAVE_PATH="${RESULTS_BASE}/${OBJ}/${METHOD}_keep${RATE_STR}"
            LOG_FILE="${SAVE_PATH}/run.log"
            
            # 创建目录
            mkdir -p "${SAVE_PATH}"
            
            echo ""
            echo "[${CURRENT_EXP}/${TOTAL_EXPERIMENTS}] 类别: ${OBJ}, 方法: ${METHOD}, 保留率: ${RATE}"
            echo "日志: ${LOG_FILE}"
            
            # 构建参数
            if [ "${RATE}" == "1.0" ]; then
                # 保留率 1.0 相当于不剪枝，作为 baseline
                ARGS="${COMMON_BASE_ARGS} --train_class ${OBJ} --checkpoint_path ${CHECKPOINT} --save_path ${SAVE_PATH}"
                echo "  (Baseline - 无剪枝)" >> "${LOG_FILE}"
            else
                ARGS="${COMMON_BASE_ARGS} --train_class ${OBJ} --checkpoint_path ${CHECKPOINT} --save_path ${SAVE_PATH} --pruning_method ${METHOD} --keep_rate ${RATE}"
            fi
            
            # 运行实验
            python test.py ${ARGS} >> "${LOG_FILE}" 2>&1
            
            # 检查运行结果
            if [ $? -eq 0 ]; then
                echo "  ✓ 完成"
                echo "[${CURRENT_EXP}/${TOTAL_EXPERIMENTS}] ${OBJ}-${METHOD}-${RATE} 完成" >> ${RESULTS_BASE}/experiment_config.txt
            else
                echo "  ✗ 失败"
                echo "[${CURRENT_EXP}/${TOTAL_EXPERIMENTS}] ${OBJ}-${METHOD}-${RATE} 失败" >> ${RESULTS_BASE}/experiment_config.txt
            fi
            
        done
    done
done

echo ""
echo "========================================"
echo "所有实验完成!"
echo "结果保存在: ${RESULTS_BASE}/"
echo "结束时间: $(date)"
echo "========================================"

# 生成结果汇总脚本
cat > ${RESULTS_BASE}/summary_results.sh << 'EOF'
#!/bin/bash
# 结果汇总脚本

echo "========================================"
echo "剪枝策略消融实验结果汇总"
echo "========================================"
echo ""

for obj_dir in */; do
    if [ -d "${obj_dir}" ]; then
        echo "类别: ${obj_dir%/}"
        echo "----------------------------------------"
        for result_dir in ${obj_dir}*/; do
            if [ -f "${result_dir}/run.log" ]; then
                method_rate=$(basename "${result_dir}")
                # 提取最后一行包含 AUROC 或 AUPR 的结果
                tail -20 "${result_dir}/run.log" | grep -E "(AUROC|AUPR|Image Level|Pixel Level)" | tail -5
                echo "  [${method_rate}]"
                echo ""
            fi
        done
        echo ""
    fi
done
EOF

chmod +x ${RESULTS_BASE}/summary_results.sh
echo "可以运行 ${RESULTS_BASE}/summary_results.sh 查看结果汇总"
