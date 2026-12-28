#!/usr/bin/env python3
########################################################################################################
# Upload data_pkg/ (math_add8m.bin + meta) or a checkpoint dir to a Kaggle Dataset via kagglehub
# (kagglehub supports the new KGAT bearer tokens; the pip `kaggle` CLI does not).
# For the HuggingFace mirror of raw/ + data_pkg/ + eval_data/ use `sow_math_data.py upload` instead.
#
# Usage:
#   upload_data.py --account 1 --handle tritueviet/sow-math-add8m-data --dir ../data_pkg
#   upload_data.py --account 1 --handle tritueviet/sow-math-ckpt --dir ./ckpt_pkg -m "step 12000"
########################################################################################################

import os, sys, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=int, default=1)
    ap.add_argument("--handle", required=True, help="owner/dataset-slug")
    ap.add_argument("--dir", required=True)
    ap.add_argument("-m", "--notes", default="update")
    args = ap.parse_args()

    # same resolution order as kg.py: ~/.kaggle/kgat.env first, then the environment
    os.environ["KAGGLE_API_TOKEN"] = kg.token(args.account)

    import kagglehub
    print(f"[upload] {args.dir} -> {args.handle}")
    kagglehub.dataset_upload(args.handle, args.dir, version_notes=args.notes)
    print(f"[upload] done: https://www.kaggle.com/datasets/{args.handle}")

if __name__ == "__main__":
    main()
