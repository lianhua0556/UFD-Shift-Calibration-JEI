# Vast.ai v16 统一单环境实验包运行指南

本包在**同一台 GPU 服务器、同一套软件栈**下完成 **4 数据集 × 3 检测器 × 6 退化条件 = 72 个 CSV（270,000 条 pre-sigmoid logit）**：
- **数据集**（均按 SHA-256 精确锁定，与正文和历史实验逐图一致）：
  - `R3GAN`：9,000 张（4,500 真 / 4,500 假）
  - `ITW-SM`：2,000 张（1,000 真 / 1,000 假，4 平台各 250/类）
  - `SDXL`：2,000 张（1,000 真 / 1,000 假，AIGIBench 扩散模型）
  - `FLUX`（FLUX.1-dev）：2,000 张（1,000 真 / 1,000 假，AIGIBench 流匹配/扩散模型）
- **检测器**：`CNNDetection (blur_jpg_prob0.5)`、`DEAR-c`、`SPAI`
- **6 退化条件**：`clean`, `jpeg90`, `jpeg75`, `jpeg50`, `jpeg30`, `resize50`

---

## 第 1 步：上传并解压（在 Vast.ai 终端执行）
将 `vastai_kit_v16.zip` 上传到 `/workspace`，然后执行：
```bash
cd /workspace
python3 -m zipfile -e vastai_kit_v16.zip .
chmod +x /workspace/vastai_kit_v16/01_setup_and_fetch.sh
```

## 第 2 步：登录 Hugging Face 并下载权重与 4 套数据
需要已获 `dkarageo/itw-sm` 访问权限的 HF 账号（可 `hf auth login` 或 `export HF_TOKEN=hf_xxx`）：
```bash
hf auth login
set -o pipefail
bash /workspace/vastai_kit_v16/01_setup_and_fetch.sh 2>&1 | tee /workspace/setup_v16.log
```
成功标志：看到 `VERIFIED R3GAN: 9000/9000`、`VERIFIED SDXL: 2000/2000`、`VERIFIED FLUX: 2000/2000`、`VERIFIED ITW-SM: 2000/2000`。

## 第 3 步：先跑 1 分钟小样本冒烟验收（必做）
```bash
set -o pipefail
python3 -u /workspace/vastai_kit_v16/02_run_v16_experiments.py --smoke 2>&1 | tee /workspace/smoke_v16.log
```
看到 `VERIFIED SMOKE: 72 CSVs, 288 finite, identity-matched logits` 和 `SMOKE COMPLETE` 即可进入全量运行。

## 第 4 步：全量运行（支持断点续跑）与下载结果包
```bash
set -o pipefail
python3 -u /workspace/vastai_kit_v16/02_run_v16_experiments.py 2>&1 | tee /workspace/full_v16.log
python3 /workspace/vastai_kit_v16/02_run_v16_experiments.py --verify-only
```
- 若中途断开，直接重跑同一命令，已完成且校验通过的 CSV 会自动 `[SKIP VERIFIED]`。
- 也可按模型或数据集分批跑，例如 `--models dear spai --datasets sdxl flux`。
- 72 个 CSV 全部通过校验后，自动生成：
  `/workspace/jei_v16/vastai_v16_results.tar.gz`
- **把 `vastai_v16_results.tar.gz` 和 `full_v16.log` 下载回本地并核对完 SHA-256 后，再销毁云端实例！**
