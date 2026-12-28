# Baselines

| Implementation | Source | Note |
|---|---|---|
| MG-STNET | https://github.com/zouguojian/Traffic-accident-prediction | audited implementation; training entrypoint |
| C-ViT | same repository | official code shipped inside the MG-STNET repository |
| GSNet | https://github.com/Echohhhhhh/GSNet | |
| TWCCnet | GSNet codebase | TWCC loss inside the GSNet code, per its paper |

The positive-weight sensitivity intervention (P5, a in {1, 3}) is the
repository-native option in each official run script. The matched-constant
(`loss-posconst-v2`) and global-scale (`loss-gscale`) controls are implemented
in `code/adapters/variant_patches.py`.
