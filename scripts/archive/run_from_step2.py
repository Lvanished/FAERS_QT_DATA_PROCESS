#!/usr/bin/env python3
"""
=============================================================================
FAERS-QT/TdP Pipeline — 从 Step 2 恢复运行 (带进度条)
=============================================================================
"""
import os, sys, time, gc, warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
sys.path.insert(0, SCRIPTS_DIR)

from tqdm import tqdm
import pandas as pd
import numpy as np

import step2_screen_qt as s2
import step3_drug_exposure as s3
import step4_compute_ror as s4
import step5_filter_smiles as s5
import step6_acquire_smiles as s6
import step7_classify as s7
import step8_generate_outputs as s8

STEPS = [
    ("Step 2: QT/TdP 事件筛选", s2),
    ("Step 3: 药物暴露处理", s3),
    ("Step 4: 不相称性分析 (ROR/PRR)", s4),
    ("Step 5: SMILES 候选筛选", s5),
    ("Step 6: PubChem SMILES 获取", s6),
    ("Step 7: 药物分类", s7),
    ("Step 8: 输出文件生成", s8),
]


def main():
    banner = "=" * 72
    print(banner)
    print("  FAERS-QT/TdP 药物警戒信号检测流程 (从 Step 2 恢复)")
    print(banner)
    print(f"  项目: {PROJECT_ROOT}")
    print()

    total_t0 = time.time()

    for i, (desc, module) in enumerate(tqdm(STEPS, desc="总体进度", unit="步", ncols=80), 1):
        print(f"\n{'─' * 60}")
        print(f"  ▶ {desc}")
        print(f"{'─' * 60}")

        t0 = time.time()
        try:
            module.main()
            gc.collect()
            elapsed = time.time() - t0
            print(f"  ✓ 完成 ({elapsed:.0f}s)")
        except Exception as e:
            print(f"  ✗ 失败: {e}")
            import traceback
            traceback.print_exc()
            print(f"\n  流程在 {desc} 处中断。")
            break

    total_elapsed = time.time() - total_t0
    print(f"\n{banner}")
    print(f"  流程结束 — 总耗时 {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
    print(f"  输出: {os.path.join(PROJECT_ROOT, 'output')}")
    print(banner)


if __name__ == "__main__":
    main()
