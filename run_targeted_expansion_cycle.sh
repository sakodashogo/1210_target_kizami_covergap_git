#!/bin/bash

# ======================================================================
# run_targeted_expansion_cycle.sh (v7.2 - 統合サマリーログ (tqdm除外) 版)
#
# ターゲット・ドリブンな訓練データ拡張のサイクルを自動実行する統括スクリプト。
#
# 実行フロー:
# (ループ開始)
# 1. (再)学習 (run_train.py --n-ensembles $N_ENSEMBLES)
# 2. 推論と外挿検知 (run_infer.py, model_0 のみ)
# 3. ビン幅の自動調整 (determine_adaptive_bins.py)
# 4. 被覆ギャップ分析 (analyze_coverage_gaps.py)
# 5. キーモチーフ抽出 (extract_key_motifs.py)
# 6. 【終了判定 2】キーモチーフが枯渇したら終了
# 7. 代理構造設計 (design_surrogate_structures.py)
# 8. 代理構造のVASP計算実行と完了待機
# 9. VASP結果を .npz に抽出 (run_extract.py --case-dir)
# 10. splits.json を更新 (make_splits.py --update)
# 11. 【終了判定 3】全アンサンブルモデルのRMSEを評価
# 12. 【終了判定 1】RMSEが収束したら終了
# (ループ終了)
#
# ▼▼▼ 変更点 (v7.2) ▼▼▼
# - Step 5 (design_surrogate_structures.py) のログ出力時、
#   tqdm プログレスバー ('Scoring templates (parallel):...%') を
#   grep -v で除外し、サマリーログが読みやすくなるようにした。
# ======================================================================

# --- 安全設定 ---
set -euo pipefail

# --- PROJECT_ROOT の定義 ---
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT="${SCRIPT_DIR}"

# --- ユーザー設定: 自動化サイクルの制御 ---
MAX_CYCLES=3     # 最大サイクル回数 (従来の安全装置)
RMSE_THRESHOLD=0.001  # 終了閾値 (eV/atom) (テストデータのエネルギーRMSE)

# ▼▼▼【追加】終了判定用の新パラメータ ▼▼▼

# 1. アンサンブル終了判定
N_ENSEMBLES=1      # サイクルごとに学習・評価するモデル数

# 2. 改善収束 (Diminishing Returns) 判定
CONVERGENCE_PATIENCE=3 # この回数連続で改善が見られなければ停止
CONVERGENCE_THRESHOLD=0.01 # 改善率がこの値(例: 1%)未満の場合「改善なし」とみなす
                           # (bc -l 用の表記)

# 3. キーモチーフ枯渇 判定
MOTIF_SCORE_THRESHOLD=0.01 # このスコア未満のモチーフは「枯渇」とみなす

# ▲▲▲ 追加ここまで ▲▲▲

# --- ユーザー設定: VASP実行環境 ---
VASP_CMD="mpirun -np 16 /home/sakoda/vasp/vasp.6.4.3/bin/vasp_std" # VASP実行コマンド (nohupはスクリプト内で制御)
VASP_TEMPLATE_DIR="${PROJECT_ROOT}/vasp_templates" # INCAR(テンプレート), POTCAR(AlFePt) が格納されたディレクトリ

# ▼▼▼【追加】Step 2: 構造生成の制御パラメータ ▼▼▼
# ----------------------------------------------------------------------
# --- ユーザー設定: 構造ジェネレータの選択 ( 'true' or 'false' ) ---
# (ここで 'false' に設定すると、design_surrogate_structures.py で
#  該当する高コストな構造探索がスキップされます)
# ----------------------------------------------------------------------
export HDNNP_GEN_ELEMENTAL="true"          # 1. 元素単体 (fcc, bcc, hcp...)
export HDNNP_GEN_SIMPLE_PROTOTYPE="true"   # 2. 単純原型 (rocksalt, cscl, L10...)
export HDNNP_GEN_INTERMETALLIC="true"      # 3. 金属間化合物 (L12, Heusler...)
export HDNNP_GEN_SPECIFIC_TERNARY="true"   # 4. 特定の三元相 (Al-Fe-Pt 固有)
export HDNNP_GEN_TCP="true"                # 5. TCP相 (A15)
export HDNNP_GEN_LAVES="true"              # 6. ラーベス相 (C14, C15)
export HDNNP_GEN_DOPED_ALLOY="true"        # 7. ドープ合金 (スーパーセル)

export HDNNP_GEN_ORTHORHOMBIC="false"      # 8. 斜方晶 (削減対象)
export HDNNP_GEN_TERNARY_FCC="false"       # 9. 三元 FCC 派生 (削減対象)
export HDNNP_GEN_TERNARY_B2="false"        # 10. 三元 B2/DO3 派生 (削減対象)
export HDNNP_GEN_TERNARY_HEXAGONAL="false" # 11. 三元 Hex 派生 (削減対象)
export HDNNP_GEN_PEROVSKITE="false"        # 12. (反)ペロブスカイト類推 (削減対象)

export HDNNP_GEN_STRAINED="true"           # 13. 歪み構造 (全ジェネレータに適用)
export HDNNP_GEN_RATTLED="true"            # 14. ラットリング構造 (代表構造に適用)

export HDNNP_GEN_DEFECT="true"         # 15. 点欠陥 (Vac, Int) [重要]
export HDNNP_GEN_SURFACE="false"       # 16. 表面モデル [コスト高のためOFF]
export HDNNP_GEN_RANDOM_ALLOY="false"  # 17. ランダム合金 [コスト高のためOFF]
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# --- スクリプト本体 (ここからは通常変更不要) ---
# ----------------------------------------------------------------------

# --- 依存コマンドの確認 ---
if ! command -v jq &> /dev/null; then
    echo "エラー: 終了判定に 'jq' コマンドが必要です。インストールしてください。" >&2
    exit 1
fi
if ! command -v bc &> /dev/null; then
    echo "エラー: 終了判定に 'bc' コマンドが必要です。インストールしてください。" >&2
    exit 1
fi
if ! command -v grep &> /dev/null; then
    echo "エラー: ログフィルターに 'grep' コマンドが必要です。" >&2
    exit 1
fi

# --- プロジェクトルートの検証 ---
if [ ! -f "${PROJECT_ROOT}/hdnnp/config.py" ]; then
    echo "エラー: プロジェクトルートの検出に失敗しました。" >&2
    echo "PROJECT_ROOTが \"${PROJECT_ROOT}\" に設定されていますが、hdnnp/config.py が見つかりません。" >&2
    exit 1
fi

# --- VASP入力準備スクリプトのパス ---
PREPARE_VASP_SCRIPT="${PROJECT_ROOT}/scripts/prepare_vasp_input.py"
if [ ! -f "${PREPARE_VASP_SCRIPT}" ]; then
    echo "エラー: VASP入力準備スクリプト ${PREPARE_VASP_SCRIPT} が見つかりません。" >&2
    echo "(スクリプトが scripts/prepare_vasp_input.py として保存されているか確認してください)" >&2
    exit 1
fi

# --- ディレクトリ構造の定義 ---
DATA_BASE_DIR="${PROJECT_ROOT}/data"
CYCLE_BASE_DIR="${PROJECT_ROOT}/expansion_cycles" # cycle_N の結果

# --- ログ関数 ---
# 標準出力とメインログファイルの両方に出力する
MAIN_LOG_FILE="${CYCLE_BASE_DIR}/cycle_main_$(date "+%Y%m%d_%H%M").log"
# ▼▼▼【変更】統合サマリーログファイルを追加 ▼▼▼
SUMMARY_LOG_FILE="${CYCLE_BASE_DIR}/ALL_CYCLES_SUMMARY.txt"
mkdir -p "${CYCLE_BASE_DIR}"

log() {
    echo -e "$(date "+%Y-%m-%d %H:%M:%S") | $1" | tee -a "${MAIN_LOG_FILE}"
}

# --- VASP実行と完了待機関数 ---
# (v6 と変更なし)
run_vasp_job() {
    local calc_dir="$1"
    local poscar_file="$2"
    local job_name
    job_name=$(basename "${calc_dir}")
    
    log "  [VASP] Preparing inputs for ${job_name} in ${calc_dir}"
    mkdir -p "${calc_dir}"
    cp "${poscar_file}" "${calc_dir}/POSCAR"
    
    python "${PREPARE_VASP_SCRIPT}" \
        --poscar "${calc_dir}/POSCAR" \
        --template-dir "${VASP_TEMPLATE_DIR}" \
        --output-dir "${calc_dir}"
    if [ $? -ne 0 ]; then
        log "  [VASP] !!! FAILED: prepare_vasp_input.py に失敗しました (${job_name})。"
        return 1
    fi
    
    log "  [VASP] Starting VASP job for ${job_name}..."
    
    local log_file="${calc_dir}/vasp.log"
    local out_file="${calc_dir}/vasp.out"
    
    cd "${calc_dir}"
    nohup ${VASP_CMD} > "${out_file}" 2> "${log_file}" &
    local vasp_pid=$!
    cd "${PROJECT_ROOT}"
    
    log "  [VASP] Job started (PID: ${vasp_pid}). Waiting for completion (watching ${log_file})..."
    
    local timeout=43200 # 12 hours
    local start_time
    start_time=$(date +%s)
    local last_mod_time=0
    local current_mod_time
    
    sleep 5
    
    if [ -f "${log_file}" ]; then
        last_mod_time=$(stat -c %Y "${log_file}")
    else
        last_mod_time=${start_time}
    fi
    
    while true; do
        if ! ps -p ${vasp_pid} > /dev/null; then
            log "  [VASP] PID ${vasp_pid} が消えました。計算が終了したか確認します。"
            break
        fi
        
        if [ -f "${log_file}" ]; then
            current_mod_time=$(stat -c %Y "${log_file}")
            if [ "${current_mod_time}" -gt "${last_mod_time}" ]; then
                last_mod_time=${current_mod_time}
            fi
        fi
        
        local elapsed_mod
        elapsed_mod=$(( $(date +%s) - last_mod_time ))
        
        if [ ${last_mod_time} -ne 0 ] && [ ${elapsed_mod} -gt 1200 ]; then
             log "  [VASP] vasp.log の更新が ${elapsed_mod} 秒間停止しました。計算完了とみなします。"
             if ps -p ${vasp_pid} > /dev/null; then
                 log "  [VASP] Warning: PID ${vasp_pid} はまだ生きていますが、ログが停止したため kill します。"
                 kill ${vasp_pid}
             fi
             break
        fi

        local elapsed_total
        elapsed_total=$(( $(date +%s) - start_time ))
        if [ ${elapsed_total} -gt ${timeout} ]; then
            log "  [VASP] !!! FAILED: タイムアウト (${timeout}秒) しました。PID ${vasp_pid} を kill します。"
            kill -9 ${vasp_pid}
            return 1
        fi
        
        sleep 30
    done
    
    if [ ! -f "${calc_dir}/OUTCAR" ] || ! grep -q "writing wavefunctions" "${calc_dir}/vasp.out"; then
        log "  [VASP] !!! FAILED: PIDは終了しましたが、OUTCAR または vasp.out に完了メッセージ('writing wavefunctions')が見つかりません (${job_name})。"
        log "  [VASP] vasp.out の内容を確認してください: ${calc_dir}/vasp.out"
        return 1
    fi
    
    log "  [VASP] Job ${job_name} が正常に完了しました。"
    return 0
}


# --- メイン実行部 ---
log "========================================================================"
log "--- HDNNP 全自動拡張サイクル開始 (3x 終了判定モード) ---"
log "プロジェクトルート: ${PROJECT_ROOT}"
log "最大サイクル数: ${MAX_CYCLES}"
log "終了RMSE閾値: ${RMSE_THRESHOLD} eV/atom"
log "アンサンブル数: ${N_ENSEMBLES}"
log "収束判定 (Patience): ${CONVERGENCE_PATIENCE} cycles"
log "収束判定 (Threshold): ${CONVERGENCE_THRESHOLD} (1.0 = 100%)"
log "モチーフ枯渇 (Threshold): ${MOTIF_SCORE_THRESHOLD} (score)"
log "========================================================================"

# ▼▼▼【変更】統合サマリーログファイルを初期化 ▼▼▼
echo "HDNNP Automated Expansion Cycle Summary" > "${SUMMARY_LOG_FILE}"
echo "Run started at: $(date)" >> "${SUMMARY_LOG_FILE}"
echo "=======================================" >> "${SUMMARY_LOG_FILE}"

# --- サイクル 0 のデータ準備 ---
if [ ! -d "${DATA_BASE_DIR}/cycle_0/processed" ] || [ ! -f "${DATA_BASE_DIR}/cycle_0/processed/splits.json" ]; then
    log "!!! エラー: サイクル 0 のデータが見つかりません。"
    log "    ${DATA_BASE_DIR}/cycle_0/processed/ ディレクトリと"
    log "    ${DATA_BASE_DIR}/cycle_0/processed/splits.json ファイルを準備してください。"
    log "    (既存の data/processed と data/processed/splits.json を data/cycle_0/processed/ にコピーしてください)"
    exit 1
fi
if [ ! -d "${VASP_TEMPLATE_DIR}" ] || [ ! -f "${VASP_TEMPLATE_DIR}/POTCAR" ]; then
    log "!!! エラー: VASPテンプレートディレクトリが見つかりません。"
    log "    ${VASP_TEMPLATE_DIR} に POTCAR (AlFePt) と INCAR (テンプレート) を配置してください。"
    exit 1
fi


# ▼▼▼【追加】収束判定用の状態変数 (ループ外) ▼▼▼
# (bash 4+ が必要。もし bash 3 の場合はファイルに書き出す方式に変更してください)
declare -a PREVIOUS_MAX_RMSE_LIST=()
CONVERGENCE_COUNTER=0 # 改善しなかった回数をカウント


# --- メインサイクルループ ---
for i in $(seq 0 $((MAX_CYCLES - 1))); do
    # ▼▼▼【変更】サイクル開始ログを SUMMARY_LOG_FILE にも追記 ▼▼▼
    log "" | tee -a "${SUMMARY_LOG_FILE}"
    log "==================== [ サイクル $i 開始 ] ====================" | tee -a "${SUMMARY_LOG_FILE}"
    
    CURRENT_DATA_DIR="${DATA_BASE_DIR}/cycle_${i}/processed"
    CURRENT_CHECKPOINT_DIR="${CYCLE_BASE_DIR}/cycle_${i}"
    CURRENT_LOG_FILE="${CURRENT_CHECKPOINT_DIR}/cycle_${i}_run.log"
    
    mkdir -p "${CURRENT_CHECKPOINT_DIR}"
    
    # (teeでコンソールとサイクル別ログファイルに出力)
    {
        log "使用データ: ${CURRENT_DATA_DIR}"
        log "出力先: ${CURRENT_CHECKPOINT_DIR}"

        # ---
        # 暫定対応: config.py が参照する data/processed を、
        # 現在のサイクルのデータディレクトリへのシンボリックリンクとして設定
        # ---
        rm -f "${PROJECT_ROOT}/data/processed" # 既存のリンクを削除
        ln -sfn "${CURRENT_DATA_DIR}" "${PROJECT_ROOT}/data/processed"
        log "[Symlink created: data/processed -> ${CURRENT_DATA_DIR}]"


        # --- Step 1: HDNNPモデルの学習 ---
        log "[Step 1/9] Running Training (run_train.py)..."
        # ▼▼▼【変更】--n-ensembles に $N_ENSEMBLES を渡す ▼▼▼
        python "${PROJECT_ROOT}/scripts/run_train.py" \
            --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
            --n-ensembles ${N_ENSEMBLES}
        
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Training failed"; exit 1; fi

        # --- Step 2: 推論と外挿原子の特定 ---
        # (分析フェーズでは、アンサンブルの代表として model_0 のみを使用する)
        log "[Step 2/9] Running Inference (run_infer.py for model_0)..."
        INFER_LOG_FILE="${CURRENT_CHECKPOINT_DIR}/infer_cycle_${i}_model_0.log"
        
        # ▼▼▼【変更】修正版 run_infer.py を呼び出す ▼▼▼
        python "${PROJECT_ROOT}/scripts/run_infer.py" \
            --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
            --model-file "model_0.pt" \
            --metrics-file "metrics_0.json" > "${INFER_LOG_FILE}" 2>&1
        
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Inference (model_0) failed"; exit 1; fi
        
        log "[Step 2/9] Diagnosing Outliers (diagnose_outliers.py based on model_0)..."
        # ▼▼▼【変更】stdout を SUMMARY_LOG_FILE に追記 ▼▼▼
        python "${PROJECT_ROOT}/scripts/diagnose_outliers.py" --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" --log-file "${INFER_LOG_FILE}" | tee -a "${SUMMARY_LOG_FILE}"
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Outlier diagnosis failed"; exit 1; fi

        # ▼▼▼【追加】Step 2.5: ビン幅の自動調整 (Adaptive Binning) ▼▼▼
        log "[Step 2.5] Determining Adaptive Bin Widths (FWHM-based)..."
        
        # 新規スクリプトを実行
        python "${PROJECT_ROOT}/scripts/determine_adaptive_bins.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}"
        
        # 実行結果に応じて変数を設定
        if [ $? -ne 0 ]; then
            log "!!! WARNING: Adaptive binning failed. Using default values."
            ADAPT_DIST_BIN=0.1
            ADAPT_ANGLE_BIN=5.0
        else
            # 出力されたJSONから値を読み込む (Pythonワンライナーでjq依存を回避)
            ADAPT_BINS_FILE="${CURRENT_CHECKPOINT_DIR}/adaptive_bins.json"
            
            ADAPT_DIST_BIN=$(python -c "import json; print(json.load(open('${ADAPT_BINS_FILE}'))['distance_bin_width'])")
            ADAPT_ANGLE_BIN=$(python -c "import json; print(json.load(open('${ADAPT_BINS_FILE}'))['angle_bin_width'])")
            
            log "  -> Using Adaptive Bins: Dist=${ADAPT_DIST_BIN} A, Angle=${ADAPT_ANGLE_BIN} deg"
            # サマリーログにも記録
            echo "  [Cycle $i] Adaptive Bins: Dist=${ADAPT_DIST_BIN} A, Angle=${ADAPT_ANGLE_BIN} deg" >> "${SUMMARY_LOG_FILE}"
        fi
        # ▲▲▲ 追加ここまで ▲▲▲

        # --- Step 3: 被覆ギャップ分析 ---
        log "[Step 3/9] Analyzing Coverage Gaps (analyze_coverage_gaps.py)..."
        
        # ▼▼▼【変更】自動調整されたビン幅変数を引数として渡す ▼▼▼
        python "${PROJECT_ROOT}/scripts/analyze_coverage_gaps.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" \
            --distance-bin-width "${ADAPT_DIST_BIN}" \
            --angle-bin-width "${ADAPT_ANGLE_BIN}"
        # ▲▲▲ 変更ここまで ▲▲▲
        
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Coverage gap analysis failed"; exit 1; fi

        # --- Step 4: キーモチーフの抽出 ---
        log "[Step 4/9] Extracting Key Motifs (extract_key_motifs.py)..."
        MOTIF_FILE="${CURRENT_CHECKPOINT_DIR}/key_motifs.json" # パスを定義
        
        # ▼▼▼【変更】stdout を SUMMARY_LOG_FILE に追記 ▼▼▼
        python "${PROJECT_ROOT}/scripts/extract_key_motifs.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" | tee -a "${SUMMARY_LOG_FILE}"
        if [ $? -ne 0 ]; then log "!!! FAILED [Cycle $i]: Key motif extraction failed"; exit 1; fi

        # ▼▼▼【追加】Step 4.5: 終了判定 (キーモチーフ枯渇) ▼▼▼
        log "[Step 4.5] Checking for motif exhaustion..."
        if [ ! -f "${MOTIF_FILE}" ]; then
            log "!!! ERROR [Cycle $i]: ${MOTIF_FILE} が見つかりません。"
            exit 1
        fi
        
        # jq を使い、指定した閾値($MOTIF_SCORE_THRESHOLD)を超えるモチーフの数をカウント
        HIGH_SCORE_MOTIF_COUNT=$(jq \
            --argjson threshold ${MOTIF_SCORE_THRESHOLD} \
            '(.target_distances | map(select(.score > $threshold)) | length) + (.target_angles | map(select(.score > $threshold)) | length)' \
            "${MOTIF_FILE}")
            
        if [ $? -ne 0 ]; then
            log "!!! ERROR [Cycle $i]: ${MOTIF_FILE} のパースに失敗しました。"
            exit 1
        fi
        
        log "  Found ${HIGH_SCORE_MOTIF_COUNT} key motifs with score > ${MOTIF_SCORE_THRESHOLD}."
        
        if [ "${HIGH_SCORE_MOTIF_COUNT}" -eq 0 ]; then
            log "--- 終了条件達成 (キーモチーフ枯渇) ---"
            log "高スコアのキーモチーフが新たに見つかりませんでした。"
            log "サイクル ${i} で自動化プロセスを終了します。"
            # ▼▼▼【変更】終了ログを SUMMARY_LOG_FILE に追記 ▼▼▼
            echo "--- 終了条件達成 (キーモチーフ枯渇) ---" >> "${SUMMARY_LOG_FILE}"
            break # メインの for ループを抜ける
        fi
        # ▲▲▲ 判定ここまで ▲▲▲

        # --- Step 5: 代理構造の設計 ---
        log "[Step 5/9] Designing Surrogate Structure (design_surrogate_structures.py)..."
        
        # ▼▼▼【変更 v7.2】stdout/stderr を SUMMARY_LOG_FILE に追記 (tqdm プログレスバーを除外) ▼▼▼
        # 'Scoring templates (parallel):' で始まり '%' を含む行を grep -v で除外
        python "${PROJECT_ROOT}/scripts/design_surrogate_structures.py" \
            --checkpoint-dir "${CURRENT_CHECKPOINT_DIR}" \
            --parallel 2>&1 | grep -v 'Scoring templates (parallel):.*%' | tee -a "${SUMMARY_LOG_FILE}"
        # ▲▲▲ 変更 v7.2 ▲▲▲
        
        # (grepでパイプした先の終了ステータスではなく、pythonの終了ステータスを確認するために 'pipefail' が set -o で必要)
        if [ ${PIPESTATUS[0]} -ne 0 ]; then 
            log "!!! FAILED [Cycle $i]: Surrogate structure design failed (Python script failed)"; 
            echo "!!! FAILED [Cycle $i]: Surrogate structure design failed" >> "${SUMMARY_LOG_FILE}"
            exit 1; 
        fi
        
        candidate_dir="${CURRENT_CHECKPOINT_DIR}/dft_candidates"
        
        log "[Step 5/9] Searching for 'best_template_*.poscar' files..."
        poscar_files=$(find "${candidate_dir}" -name "best_template_*.poscar")
        
        if [ -z "${poscar_files}" ]; then
            log "!!! FAILED [Cycle $i]: 'best_template_*.poscar' が dft_candidates/ に見つかりませんでした。"
            log "    design_surrogate_structures.py が失敗したか、テンプレート構造が見つからなかった可能性があります。"
            log "    サイクルを停止します。"
            # ▼▼▼【変更】終了ログを SUMMARY_LOG_FILE に追記 ▼▼▼
            echo "!!! FAILED [Cycle $i]: 'best_template_*.poscar' が見つからず停止します。" >> "${SUMMARY_LOG_FILE}"
            exit 1
        fi
        
        # --- Step 6: [自動化] 代理構造のVASP計算 ---
        log "[Step 6/9] Running VASP Calculations (Template-Only)..."
        vasp_calc_base_dir="${CURRENT_CHECKPOINT_DIR}/dft_calculations"
        all_vasp_success=true
        
        for poscar_file in ${poscar_files}; do
            structure_name=$(basename "${poscar_file}" .poscar)
            calc_dir="${vasp_calc_base_dir}/${structure_name}"
            
            run_vasp_job "${calc_dir}" "${poscar_file}"
            if [ $? -ne 0 ]; then
                log "!!! FAILED [Cycle $i]: VASP job ${structure_name} に失敗しました。"
                all_vasp_success=false
            fi
        done
        
        if [ "${all_vasp_success}" = false ]; then
            log "!!! ERROR [Cycle $i]: VASP計算の一部が失敗しました。サイクルを停止します。"
            # ▼▼▼【変更】終了ログを SUMMARY_LOG_FILE に追記 ▼▼▼
            echo "!!! FAILED [Cycle $i]: VASP計算の一部が失敗し停止します。" >> "${SUMMARY_LOG_FILE}"
            exit 1
        fi
        log "[Step 6/9] VASP Calculations completed."

        # --- 次のサイクルのディレクトリ準備 ---
        next_cycle_num=$((i + 1))
        NEXT_DATA_DIR_RAW="${DATA_BASE_DIR}/cycle_${next_cycle_num}/raw"
        NEXT_DATA_DIR_PROCESSED="${DATA_BASE_DIR}/cycle_${next_cycle_num}/processed"
        
        log "[Step 7/9] Preparing data for Cycle ${next_cycle_num}..."
        mkdir -p "${NEXT_DATA_DIR_RAW}"
        mkdir -p "${NEXT_DATA_DIR_PROCESSED}"
        
        log "  Copying old processed data from ${CURRENT_DATA_DIR} to ${NEXT_DATA_DIR_PROCESSED}..."
        cp -r "${CURRENT_DATA_DIR}/"* "${NEXT_DATA_DIR_PROCESSED}/"
        
        # --- Step 7: [自動化] VASP結果を .npz に抽出 ---
        log "[Step 7/9] Extracting new VASP data (run_extract.py)..."
        for calc_dir in "${vasp_calc_base_dir}"/*; do
            if [ -d "${calc_dir}" ] && [ -f "${calc_dir}/OUTCAR" ]; then
                structure_name=$(basename "${calc_dir}")
                log "  Extracting ${structure_name}..."
                python "${PROJECT_ROOT}/scripts/run_extract.py" \
                    --case-dir "${calc_dir}" \
                    --out-dir "${NEXT_DATA_DIR_PROCESSED}" \
                    --name-prefix "surrogate_cycle${i}_${structure_name}"
                if [ $? -ne 0 ]; then
                    log "!!! FAILED [Cycle $i]: run_extract.py が ${structure_name} の抽出に失敗しました。"
                    exit 1
                fi
            fi
        done
        
        # --- Step 8: [自動化] splits.json を更新 ---
        log "[Step 8/9] Updating splits.json (make_splits.py --update)..."
        python "${PROJECT_ROOT}/scripts/make_splits.py" \
            --processed-dir "${NEXT_DATA_DIR_PROCESSED}" \
            --update \
            --base-splits-json "${NEXT_DATA_DIR_PROCESSED}/splits.json" \
            --splits-filename "splits.json"
        if [ $? -ne 0 ]; then
            log "!!! FAILED [Cycle $i]: make_splits.py --update に失敗しました。"
            exit 1
        fi

        # --- Step 9: [自動化] RMSEを評価し、終了判定 ---
        log "[Step 9/9] Checking termination criteria (Ensemble RMSE & Convergence)..."
        
        ALL_MODELS_PASSED_THRESHOLD=true
        CURRENT_MAX_RMSE="0.0" # 文字列として初期化
        
        # --- 判定 3: アンサンブル学習による終了判定 ---
        for ens_idx in $(seq 0 $((N_ENSEMBLES - 1))); do
            MODEL_NAME="model_${ens_idx}.pt"
            METRICS_FILE="metrics_${ens_idx}.json"
            
            log "  Evaluating ensemble model ${ens_idx} (${MODEL_NAME})..."
            
            # (model_0 以外を実行。model_0 は Step 2 で実行済み)
            if [ $ens_idx -ne 0 ]; then
                # (ログファイルは /dev/null に捨て、エラー時のみメインログに出力)
                python "${PROJECT_ROOT}/scripts/run_infer.py" \
                    --CHECKPOINT_DIR "${CURRENT_CHECKPOINT_DIR}" \
                    --model-file "${MODEL_NAME}" \
                    --metrics-file "${METRICS_FILE}" > /dev/null 2>&1
                
                if [ $? -ne 0 ]; then
                    log "!!! ERROR [Cycle $i]: run_infer.py (model_${ens_idx}) が失敗しました。"
                    ALL_MODELS_PASSED_THRESHOLD=false
                    CURRENT_MAX_RMSE="999.0" # 失敗時は大きな値
                    break
                fi
            fi

            METRICS_PATH="${CURRENT_CHECKPOINT_DIR}/${METRICS_FILE}"
            if [ ! -f "${METRICS_PATH}" ]; then
                log "!!! ERROR [Cycle $i]: ${METRICS_FILE} が見つかりません。"
                ALL_MODELS_PASSED_THRESHOLD=false
                CURRENT_MAX_RMSE="999.0" # 失敗時は大きな値
                break # このアンサンブル評価ループを抜ける
            fi
            
            # Pythonを使ってjqの代わりにパース (jq非依存にする)
            current_rmse=$(python -c "import json; f=open(r'${METRICS_PATH}'); data=json.load(f); print(data.get('Test', {}).get('Energy RMSE (eV/atom)', 'null')); f.close()")
            
            if [ -z "${current_rmse}" ] || [ "${current_rmse}" == "null" ]; then
                 log "!!! ERROR [Cycle $i]: ${METRICS_FILE} から RMSE を読み取れませんでした。"
                 ALL_MODELS_PASSED_THRESHOLD=false
                 CURRENT_MAX_RMSE="999.0"
                 break
            fi
            
            # ▼▼▼【変更】RMSEログを SUMMARY_LOG_FILE に追記 ▼▼▼
            log "    Model ${ens_idx} RMSE: ${current_rmse} eV/atom" | tee -a "${SUMMARY_LOG_FILE}"

            # 1. 閾値判定 (bc -l を使用)
            if (( $(echo "${current_rmse} > ${RMSE_THRESHOLD}" | bc -l) )); then
                log "    -> RMSEが閾値 (${RMSE_THRESHOLD}) を超えました。"
                ALL_MODELS_PASSED_THRESHOLD=false
            fi
            
            # 2. このサイクルの「最大RMSE」を更新
            if (( $(echo "${current_rmse} > ${CURRENT_MAX_RMSE}" | bc -l) )); then
                CURRENT_MAX_RMSE=${current_rmse}
            fi
        done
        
        # ▼▼▼【変更】最大RMSEログを SUMMARY_LOG_FILE に追記 ▼▼▼
        log "  Current Cycle Max RMSE (all ensembles): ${CURRENT_MAX_RMSE}" | tee -a "${SUMMARY_LOG_FILE}"
        
        # --- (判定3) アンサンブル全員が閾値クリアなら終了 ---
        if [ "${ALL_MODELS_PASSED_THRESHOLD}" = true ]; then
            log "--- 終了条件達成 (アンサンブルRMSE) ---"
            log "全 ${N_ENSEMBLES} モデルのRMSEが閾値 (${RMSE_THRESHOLD}) を下回りました。"
            log "サイクル ${i} で自動化プロセスを終了します。"
            # ▼▼▼【変更】終了ログを SUMMARY_LOG_FILE に追記 ▼▼▼
            echo "--- 終了条件達成 (アンサンブルRMSE) ---" >> "${SUMMARY_LOG_FILE}"
            break
        fi

        # --- 判定 1: 改善の収束 (Diminishing Returns) ---
        log "  Checking for convergence (Diminishing Returns)..."
        LAST_MAX_RMSE=""
        if [ ${#PREVIOUS_MAX_RMSE_LIST[@]} -gt 0 ]; then
            # 配列の最後の要素を取得
            LAST_MAX_RMSE=${PREVIOUS_MAX_RMSE_LIST[${#PREVIOUS_MAX_RMSE_LIST[@]}-1]}
        fi

        IMPROVEMENT_OCCURRED=false
        # LAST_MAX_RMSE が空でなく、かつ 0 より大きい場合のみ bc を実行
        if [ -n "${LAST_MAX_RMSE}" ] && (( $(echo "${LAST_MAX_RMSE} > 0" | bc -l) )); then
            # 改善率 = (前回 - 今回) / 前回
            IMPROVEMENT_RATE=$(echo "scale=10; (${LAST_MAX_RMSE} - ${CURRENT_MAX_RMSE}) / ${LAST_MAX_RMSE}" | bc -l)
            
            log "    Last Max RMSE: ${LAST_MAX_RMSE}, Current Max RMSE: ${CURRENT_MAX_RMSE}"
            log "    Improvement Rate: ${IMPROVEMENT_RATE} (Threshold: ${CONVERGENCE_THRESHOLD})"
            
            if (( $(echo "${IMPROVEMENT_RATE} > ${CONVERGENCE_THRESHOLD}" | bc -l) )); then
                IMPROVEMENT_OCCURRED=true
            fi
        else
            # 最初のサイクル(i=0)は、比較対象がないため「改善した」とみなす
            log "    (First cycle or last RMSE was 0, skipping convergence check this time)"
            IMPROVEMENT_OCCURRED=true
        fi
        
        # 収束カウンターの更新
        if [ "${IMPROVEMENT_OCCURRED}" = true ]; then
            log "    -> Improvement detected. Resetting convergence counter."
            CONVERGENCE_COUNTER=0
        else
            CONVERGENCE_COUNTER=$((CONVERGENCE_COUNTER + 1))
            log "    -> No significant improvement. Counter at ${CONVERGENCE_COUNTER}/${CONVERGENCE_PATIENCE}."
        fi
        
        # 履歴に現在の最大RMSEを追加
        PREVIOUS_MAX_RMSE_LIST+=(${CURRENT_MAX_RMSE})
        
        # (判定1) 収束カウンターが閾値に達したら終了 ---
        if [ ${CONVERGENCE_COUNTER} -ge ${CONVERGENCE_PATIENCE} ]; then
            log "--- 終了条件達成 (改善の収束) ---"
            log "RMSEの改善が ${CONVERGENCE_PATIENCE} サイクル連続で見られませんでした。"
            log "サイクル ${i} で自動化プロセスを終了します。"
            # ▼▼▼【変更】終了ログを SUMMARY_LOG_FILE に追記 ▼▼▼
            echo "--- 終了条件達成 (改善の収束) ---" >> "${SUMMARY_LOG_FILE}"
            break
        fi
        
        log "RMSEが閾値に達していません。次のサイクルに進みます。"

    } 2>&1 | tee "${CURRENT_LOG_FILE}"
    
    if [ $i -eq $((MAX_CYCLES - 1)) ]; then
        log "--- 最大サイクル数 (${MAX_CYCLES}) に達しました ---"
        log "自動化プロセスを終了します。"
        # ▼▼▼【変更】終了ログを SUMMARY_LOG_FILE に追記 ▼▼▼
        echo "--- 最大サイクル数 (${MAX_CYCLES}) に達し終了 ---" >> "${SUMMARY_LOG_FILE}"
    fi
    
done

# --- 最終シンボリックリンクを削除 ---
rm -f "${PROJECT_ROOT}/data/processed"
log "[Symlink data/processed removed]"

log "========================================================================"
log "--- HDNNP 全自動拡張サイクル終了 ---"
log "メインログ: ${MAIN_LOG_FILE}"
# ▼▼▼【変更】統合サマリーログファイルのパスを通知 ▼▼▼
log "統合サマリーログ: ${SUMMARY_LOG_FILE}"
log "========================================================================"
# ▼▼▼【変更】統合サマリーログファイルにも終了を通知 ▼▼▼
echo "=======================================" >> "${SUMMARY_LOG_FILE}"
echo "Run finished at: $(date)" >> "${SUMMARY_LOG_FILE}"

exit 0