"""DEC-1：从打法读实力的第一个试验。

schema   座位级打法计数表的列定义（唯一的定义来源）
kernel   按事件顺序数各项计数的 Numba 内核
build    按年份生成 ~/riichiskill/runs/dec1/seat_stats/<年>.parquet
progress 进度日志（progress/DEC-1.txt）
"""
