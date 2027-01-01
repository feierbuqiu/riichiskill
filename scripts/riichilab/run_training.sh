#!/bin/bash
# 训练专用：和 run.sh 一样，只是 HOME 换成 D/work/train，和其他结果互不干扰
RUN_HOME=train exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run.sh" "$@"
