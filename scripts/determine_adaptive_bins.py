#!/usr/bin/env python3
"""
scripts/determine_adaptive_bins.py

訓練データのRDF/ADF分布を解析し、主要ピークのFWHM（半値全幅）に基づいて
最適なビン幅（刻み幅）を決定し、adaptive_bins.json に出力する。
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import scipy.signal

# プロジェクトルートをsys.pathに追加してインポート可能にする
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# 既存の分析スクリプトから関数を再利用するためのパス設定
try:
    # プロジェクトルートから実行された場合
    from scripts.analyze_coverage_gaps import (
        compute_rdf_histograms, 
        compute_adf_histograms
    )
except ImportError:
    # scriptsディレクトリ内のモジュールとして認識されない場合の対策
    sys.path.append(str(project_root / "scripts"))
    try:
        from analyze_coverage_gaps import (
            compute_rdf_histograms, 
            compute_adf_histograms
        )
    except ImportError:
        print("[ERROR] Could not import analyze_coverage_gaps. Ensure scripts/analyze_coverage_gaps.py exists.", file=sys.stderr)
        sys.exit(1)

def calculate_optimal_bin_width(hist: np.ndarray, bin_edges: np.ndarray, 
                                mode: str, default_val: float) -> float:
    """
    ヒストグラムの主要ピークのFWHMを計算し、推奨ビン幅を返す。
    """
    # ビン幅（分解能）
    bin_step = bin_edges[1] - bin_edges[0]
    
    # 1. ピーク検出
    # 高さ: 最大値の10%以上, 距離: ある程度離れていること
    # distanceパラメータはビン数で指定
    min_distance_bins = max(1, int(0.5 / bin_step)) if mode == 'distance' else max(1, int(10.0 / bin_step))
    
    peaks, properties = scipy.signal.find_peaks(
        hist, 
        height=np.max(hist) * 0.1, 
        distance=min_distance_bins
    )
    
    if len(peaks) == 0:
        print(f"[WARN] No peaks found in {mode} distribution. Using default: {default_val}")
        return default_val

    # 2. 幅の計算 (rel_height=0.5 -> 半値全幅 FWHM)
    results_half = scipy.signal.peak_widths(hist, peaks, rel_height=0.5)
    widths = results_half[0]  # 幅（ビン数単位）
    
    # 3. 代表ピークの選択
    # 戦略: 「最も高いピーク」をその物質の代表的な結合/角度とみなす
    max_peak_idx = np.argmax(properties['peak_heights'])
    fwhm_pixels = widths[max_peak_idx]
    
    # 物理単位への変換
    fwhm_physical = fwhm_pixels * bin_step
    
    # 4. 推奨ビン幅の算出 (FWHM の 50%)
    recommended = fwhm_physical * 0.5
    
    # 5. 安全装置（下限値・丸め）
    if mode == 'distance':
        # 距離: 下限 0.05 Å, 小数点3桁 (0.001の位まで)
        final_val = max(0.05, round(recommended, 3))
    else:
        # 角度: 下限 2.0 度, 小数点1桁
        final_val = max(2.0, round(recommended, 1))
        
    print(f"[INFO] {mode.upper()}: Max Peak at {bin_edges[peaks[max_peak_idx]]:.2f}, "
          f"FWHM={fwhm_physical:.4f} -> Recommended Bin Width={final_val}")
    
    return final_val

def main():
    parser = argparse.ArgumentParser(description="Determine adaptive bin widths based on FWHM.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the checkpoint directory containing config_used.json")
    # 高解像度解析用の設定（デフォルト値は十分細かい値）
    parser.add_argument('--high-res-dist', type=float, default=0.01, help="High resolution step for RDF (Angstrom)")
    parser.add_argument('--high-res-angle', type=float, default=0.5, help="High resolution step for ADF (Degree)")
    args = parser.parse_args()

    # --- 設定読み込み ---
    config_path = args.checkpoint_dir / "config_used.json"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR', hdnnp_config.PROCESSED_DATA_DIR))
        R_CUT = float(config_data.get('R_CUT', hdnnp_config.R_CUT))
        Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', hdnnp_config.Z2ELEMENT).items()}
    else:
        print("[WARN] config_used.json not found. Using defaults from hdnnp.config.")
        PROCESSED_DATA_DIR = hdnnp_config.PROCESSED_DATA_DIR
        R_CUT = hdnnp_config.R_CUT
        Z2ELEMENT = hdnnp_config.Z2ELEMENT

    # --- 訓練データリストの取得 ---
    splits_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_path.exists():
        sys.exit(f"[ERROR] splits.json not found at {splits_path}")
    
    with open(splits_path, 'r') as f:
        splits = json.load(f)
    train_files = splits.get('train', [])
    
    if not train_files:
        sys.exit("[ERROR] No training files found in splits.json.")

    print(f"Analyzing {len(train_files)} training structures for adaptive binning...")

    # --- 1. RDF 解析 (距離) ---
    rdf_bins = int(R_CUT / args.high_res_dist)
    print(f"Computing High-Res RDF (step={args.high_res_dist} A)...")
    
    # 全訓練データのヒストグラムを取得
    rdf_hists, rdf_edges = compute_rdf_histograms(
        train_files, PROCESSED_DATA_DIR, Z2ELEMENT, R_CUT, rdf_bins
    )
    
    # Global RDF (全原子ペアの分布を合算して平均的な挙動を見る)
    if rdf_hists:
        # 辞書の値を全て足し合わせる
        global_rdf = np.sum(list(rdf_hists.values()), axis=0)
        # 正規化（ピーク形状を見るだけなら必須ではないが、扱いやすくするため）
        if global_rdf.sum() > 0:
            global_rdf = global_rdf / global_rdf.sum()
        
        # 最適ビン幅を計算 (デフォルト 0.1 Å)
        rec_dist_bin = calculate_optimal_bin_width(
            global_rdf, rdf_edges, mode='distance', default_val=0.1
        )
    else:
        print("[WARN] No RDF data computed. Using default 0.1 A.")
        rec_dist_bin = 0.1

    # --- 2. ADF 解析 (角度) ---
    adf_bins = int(180.0 / args.high_res_angle)
    print(f"Computing High-Res ADF (step={args.high_res_angle} deg)...")
    
    adf_hists, adf_edges = compute_adf_histograms(
        train_files, PROCESSED_DATA_DIR, Z2ELEMENT, R_CUT, adf_bins
    )
    
    # Global ADF (全トリプレットの分布を合算)
    if adf_hists:
        global_adf = np.sum(list(adf_hists.values()), axis=0)
        if global_adf.sum() > 0:
            global_adf = global_adf / global_adf.sum()
            
        # 最適ビン幅を計算 (デフォルト 5.0 度)
        rec_angle_bin = calculate_optimal_bin_width(
            global_adf, adf_edges, mode='angle', default_val=5.0
        )
    else:
        print("[WARN] No ADF data computed. Using default 5.0 deg.")
        rec_angle_bin = 5.0

    # --- 3. 結果の保存 ---
    output_data = {
        "distance_bin_width": rec_dist_bin,
        "angle_bin_width": rec_angle_bin,
        "parameters": {
            "high_res_dist": args.high_res_dist,
            "high_res_angle": args.high_res_angle
        }
    }
    
    output_path = args.checkpoint_dir / "adaptive_bins.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4)
    
    print(f"Adaptive bin settings saved to: {output_path}")
    print(f"  -> Distance Bin: {rec_dist_bin} A")
    print(f"  -> Angle Bin:    {rec_angle_bin} deg")

if __name__ == "__main__":
    main()