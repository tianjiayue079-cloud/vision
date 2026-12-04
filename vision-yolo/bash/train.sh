#!/usr/bin/env bash
# 本文件是 Bash 命令阅读与注释练习，请勿作为训练入口执行。

# 进入用户主目录（~）下的 vision_yolo 项目目录，后续相对路径从这里计算
cd ~/vision_yolo
# 打印当前工作目录的绝对路径，确认已处在预期项目目录
pwd
# 以长列表（-l）显示训练图片目录，包括隐藏项（-a），并用易读单位（-h）显示大小
ls -lah dataset/images/train
# 递归查找 images 下名称以 .jpg 结尾的项，用管道把路径交给 wc -l 按行统计数量
find dataset/images -name "*.jpg" | wc -l

# 创建 runs/logs 和 backup。-p 会补建上级目录，目标目录已存在时也可继续
mkdir -p runs/logs backup
# 把原配置 dataset/data.yaml 复制到 backup/data_backup.yaml，保留源文件
cp dataset/data.yaml backup/data_backup.yaml
# 把备份文件从 backup 移到 runs/logs 目录，保留 data_backup.yaml 文件名
mv backup/data_backup.yaml runs/logs/
# 删除刚移到 runs/logs 下的 data_backup.yaml 文件
rm runs/logs/data_backup.yaml

# 为项目中的 scripts/train.sh 增加可执行权限，这一步只改权限
chmod +x scripts/train.sh
# 执行当前目录下的训练脚本。> 创建或覆盖日志，2>&1 把标准错误并入已重定向的标准输出
./scripts/train.sh > runs/logs/train.log 2>&1
# 显示训练日志最后 20 行。-n 20 指定行数
tail -n 20 runs/logs/train.log
# 跟踪训练日志新增内容，按 Ctrl+C 结束跟踪并返回终端
tail -f runs/logs/train.log
# 搜索日志中包含小写 error 的行，-n 同时显示原日志行号
grep -n "error" runs/logs/train.log
# 用 >> 把完成提示追加到训练日志末尾，保留已有日志
echo "train finished" >> runs/logs/train.log

# ps aux 列出各用户的进程及 PID 等信息，包括无终端的进程。管道交给 grep 筛出含 python 的行
ps aux | grep python
# 向 PID 为 12345 的进程发送默认 SIGTERM 结束请求。12345 是示例进程号
kill 12345
