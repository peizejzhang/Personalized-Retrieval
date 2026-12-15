# 在 UofT CS Slurm 集群上跑实验（一步一步）

下面所有命令都在你自己电脑的终端里输入。`$` 后面的是要输入的命令（不要输入 `$` 本身）。

## 第 0 步：登录
```
$ ssh peize@comps0.cs.toronto.edu
```
输入密码，再在手机上确认 Duo。看到 `comps0` 的提示符就说明登录好了。

## 第 1 步：下载代码（只做一次）
```
$ cd ~
$ git clone https://github.com/peizejzhang/Personalized-LLM.git
$ cd Personalized-LLM
$ git checkout claude/project-thread-imaioe
```
（PR 合并以后就不用 checkout 这一行了。）

仓库是私有的，`git clone` 会要求输入用户名和密码：
* Username：`peizejzhang`
* Password：不是 GitHub 登录密码，而是一个 token。在浏览器打开 https://github.com/settings/tokens?type=beta → Generate new token → Repository access 选 Only select repositories → 选 Personalized-LLM → Permissions 里 Contents 设为 Read-only → 生成后复制，粘贴到 Password（粘贴时屏幕上不显示，是正常的）。

## 第 2 步：装环境 + 下载数据和模型（只做一次，大约 10–20 分钟）
```
$ bash slurm/setup_env.sh
```
最后一行出现 `SETUP OK` 就成功了。如果中间报错，把最后 20 行复制给我。

## 第 3 步：先跑一个小测试（约 10–15 分钟）
```
$ mkdir -p logs
$ sbatch slurm/smoke.sbatch
```
会显示 `Submitted batch job 123456`，这个数字是作业号。

查看排队/运行状态：
```
$ squeue -u peize
```
`ST` 一列：`PD` 是排队中，`R` 是在跑；列表里没有了就是跑完了。

看输出（把 123456 换成你的作业号）：
```
$ tail -n 30 logs/plr-smoke-123456.out
```
最后出现 `SMOKE OK` 就说明整个流程在集群上能跑通。

## 第 4 步：正式跑初步实验
```
$ bash slurm/submit_all.sh
```
它会提交两个作业：
1. `plr-prep`：构建数据、算 embedding、warmup、算梯度、做检索（预计 1–3 小时）
2. `plr-train`：8 个方法各一个子任务（base, own, random, emb_user, emb_sample, grad_user, grad_sample, two_stage），prep 成功后自动开始，每个约 20–40 分钟，会同时排队。

用 `squeue -u peize` 看状态，日志在 `logs/` 里：
```
$ ls logs/
$ tail -n 30 logs/plr-prep-<作业号>.out
```

## 第 5 步：汇总结果
全部跑完后（`squeue -u peize` 里没有作业了）：
```
$ source slurm/env.sh
$ python scripts/summarize.py --config configs/prelim.json
```
会打印一张结果表，同时保存在 `runs/prelim/results/summary.md` 和 `summary.csv`。把 `summary.md` 的内容发给我即可。

## 常见问题
* 取消作业：`scancel <作业号>`
* GPU 类型：脚本默认 `rtx_a4500`（20GB，节点最多）。如果排队太久，可以把 `slurm/*.sbatch` 里的 `--gres=gpu:rtx_a4500:1` 改成 `--gres=gpu:rtx_4090:1` 再提交。
* `prep` 中途失败：修好后直接重新 `sbatch slurm/prep.sbatch`，已完成的部分会自动跳过。
* 单独重跑某个方法（比如 emb_sample，在数组里是第 4 个，从 0 数）：`sbatch --array=4 slurm/train_eval.sbatch`
