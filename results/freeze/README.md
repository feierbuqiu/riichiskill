# Frozen manifests of the blind tests

Before each sealed data set was opened, the analysis plan, the parameter files, the trained weights and the evaluation code were frozen and their SHA-256 digests written to a manifest (Section 6.4 of the [paper](../../paper/paper.md)):

| Manifest | Blind test |
|---|---|
| [`tenhou_sha256_manifest.txt`](tenhou_sha256_manifest.txt) | Tenhou, 2025–2026 |
| [`majsoul_sha256_manifest.txt`](majsoul_sha256_manifest.txt) | Mahjong Soul, 2025–2026 |
| [`majsoul_v2_clean_jade_sha256_manifest.txt`](majsoul_v2_clean_jade_sha256_manifest.txt) | Mahjong Soul, re-estimated Jade Room parameters (games up to 19 August 2024) |

Each line gives the digest, the size in bytes, a tag and the path of one file. In the copies published here, paths on the analysis machine are written relative to the home directory (`~/`); the digests and sizes are unchanged.

## Status of each frozen file in this repository

**[`tenhou_sha256_manifest.txt`](tenhou_sha256_manifest.txt)**

| Tag | File | In this repository |
|---|---|---|
| `doc:protocol` | [`docs/验证方案_v1.md`](../../docs/验证方案_v1.md) | the frozen file, with the redactions listed below |
| `doc:estimand` | [`docs/定义与被估量规格_v2.md`](../../docs/定义与被估量规格_v2.md) | the frozen file, with the redactions listed below |
| `model:G3_weights` | `results/grp/models/G3/weights.npz` | digest only (model files are not released) |
| `model:G3_meta` | `results/grp/models/G3/meta.json` | digest only (model files are not released) |
| `code:apply3` | [`src/riichiskill/luck2/apply3.py`](../../src/riichiskill/luck2/apply3.py) | identical to the frozen file |
| `code:ura` | [`src/riichiskill/luck/ura.py`](../../src/riichiskill/luck/ura.py) | identical to the frozen file |
| `code:hier` | [`src/riichiskill/account/hier.py`](../../src/riichiskill/account/hier.py) | identical to the frozen file |
| `code:cs` | [`src/riichiskill/account/cs.py`](../../src/riichiskill/account/cs.py) | identical to the frozen file |
| `code:checks` | [`src/riichiskill/account/checks.py`](../../src/riichiskill/account/checks.py) | identical to the frozen file |
| `code:sealed_eval_th` | [`scripts/checks/th_sealed_eval.py`](../../scripts/checks/th_sealed_eval.py) | the frozen file, with the redactions listed below |
| | 3 trained networks and parameter files | digest only (model files are not released) |

**[`majsoul_sha256_manifest.txt`](majsoul_sha256_manifest.txt)**

| Tag | File | In this repository |
|---|---|---|
| `doc:protocol` | [`docs/验证方案_v1.md`](../../docs/验证方案_v1.md) | revised after freezing; the frozen text was not kept (the released copy carries the redactions listed below) |
| `doc:estimand` | [`docs/定义与被估量规格_v2.md`](../../docs/定义与被估量规格_v2.md) | the frozen file, with the redactions listed below |
| `code:p_eval` | [`src/riichiskill/ms/ind/p_eval.py`](../../src/riichiskill/ms/ind/p_eval.py) | revised after freezing; the frozen version is [`frozen/src/riichiskill/ms/ind/p_eval.py`](frozen/src/riichiskill/ms/ind/p_eval.py) |
| `code:p_next` | [`src/riichiskill/ms/ind/p_next.py`](../../src/riichiskill/ms/ind/p_next.py) | identical to the frozen file |
| `code:p_syn` | [`src/riichiskill/ms/ind/p_syn.py`](../../src/riichiskill/ms/ind/p_syn.py) | identical to the frozen file |
| `code:p_pop` | [`src/riichiskill/ms/ind/p_pop.py`](../../src/riichiskill/ms/ind/p_pop.py) | identical to the frozen file |
| `code:cli` | [`scripts/ms/ind/evaluate_account3.py`](../../scripts/ms/ind/evaluate_account3.py) | identical to the frozen file |
| `code:sealed_eval` | [`scripts/checks/ms_sealed_eval.py`](../../scripts/checks/ms_sealed_eval.py) | the frozen file, with the redactions listed below |
| | 18 trained networks and parameter files | digest only (model files are not released) |

**[`majsoul_v2_clean_jade_sha256_manifest.txt`](majsoul_v2_clean_jade_sha256_manifest.txt)**

| Tag | File | In this repository |
|---|---|---|
| `doc:protocol` | [`docs/验证方案_v1.md`](../../docs/验证方案_v1.md) | revised after freezing; the frozen text was not kept (the released copy carries the redactions listed below) |
| `doc:estimand` | [`docs/定义与被估量规格_v2.md`](../../docs/定义与被估量规格_v2.md) | the frozen file, with the redactions listed below |
| `code:p_eval` | [`src/riichiskill/ms/ind/p_eval.py`](../../src/riichiskill/ms/ind/p_eval.py) | revised after freezing; the frozen version is [`frozen/src/riichiskill/ms/ind/p_eval.py`](frozen/src/riichiskill/ms/ind/p_eval.py) |
| `code:p_next` | [`src/riichiskill/ms/ind/p_next.py`](../../src/riichiskill/ms/ind/p_next.py) | identical to the frozen file |
| `code:p_syn` | [`src/riichiskill/ms/ind/p_syn.py`](../../src/riichiskill/ms/ind/p_syn.py) | identical to the frozen file |
| `code:p_pop` | [`src/riichiskill/ms/ind/p_pop.py`](../../src/riichiskill/ms/ind/p_pop.py) | identical to the frozen file |
| `code:cli` | [`scripts/ms/ind/evaluate_account3.py`](../../scripts/ms/ind/evaluate_account3.py) | identical to the frozen file |
| `code:sealed_eval` | [`scripts/checks/ms_sealed_eval.py`](../../scripts/checks/ms_sealed_eval.py) | the frozen file, with the redactions listed below |
| | 18 trained networks and parameter files | digest only (model files are not released) |

## Redactions

The released copies of the following frozen files differ from their digests because text naming the source of the records, or describing internal reports, was removed; each removal is marked in place.

- `scripts/checks/ms_sealed_eval.py`, line 6: the names of the sealed source files
- `scripts/checks/ms_sealed_eval.py`, line 7: a note on a mislabelled source file
- `scripts/checks/ms_sealed_eval.py`, line 140: the naming pattern of the source files
- `scripts/checks/th_sealed_eval.py`, line 8: the file names of the sealed source files
- `scripts/checks/th_sealed_eval.py`, line 34: the name of the source directory
- `scripts/checks/th_sealed_eval.py`, line 146: the naming pattern of the source files
- `docs/定义与被估量规格_v2.md`, line 16: a note on a mislabelled source file
- `docs/定义与被估量规格_v2.md`, line 76: a description of how the records were obtained
- `docs/定义与被估量规格_v2.md`, line 107: a note on internal reports
- `docs/验证方案_v1.md`, line 10: the file names of the Tenhou sealed source files
- `docs/验证方案_v1.md`, line 19: a note on a mislabelled source file
- `docs/验证方案_v1.md`, line 29: the name of the source directory
- `docs/验证方案_v1.md`, line 33: a table row on a mislabelled source file
- `docs/验证方案_v1.md`, lines 31, 32, 34: the file names of the Mahjong Soul sealed source files
- `docs/验证方案_v1.md`, line 113: the file names of the Tenhou sealed source files
