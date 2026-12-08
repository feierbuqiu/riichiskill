"""VAL-3a：把第 1 级的摸牌网络（VAL-2 式 CandNet）包成 ClsNet3（nets/<目标>/<集合>/draw.pt），让 51_apply3.py 的 K = 37 推断路径（只算有未见牌的类别）
可以直接用它；曲线文件（draw_curve.json）原样复制。用法：run.sh 54_wrap_cls.py --src L1 --dst L1cls --sets main,rep
"""
import argparse
import shutil

from riichiskill.luck2 import common as C
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="L1")
    ap.add_argument("--dst", default="L1cls")
    ap.add_argument("--sets", default="main,rep")
    a = ap.parse_args()
    for s in a.sets.split(","):
        sd = C.run_dir("nets", a.src, s)
        old = NT.load_net(str(sd / "draw.pt"), "cpu")
        cn = N3.ClsNet3(old.width, old.depth)
        cn.cb.load_state_dict(old.state_dict())
        dd = C.run_dir("nets", a.dst, s)
        N3.save_net3(cn, str(dd / "draw.pt"), extra=dict(src=a.src, set=s))
        if (sd / "draw_curve.json").exists():
            shutil.copy(sd / "draw_curve.json", dd / "draw_curve.json")
        C.note(f"54_wrap_cls {a.src}/{s}/draw.pt → {a.dst}/{s}/draw.pt（ClsNet3 {old.width}×{old.depth}）", progress=False)


if __name__ == "__main__":
    main()
