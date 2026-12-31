#!/usr/bin/env python3
"""Follow-up on four previously unused long prompts, with frozen BF16 layer sets."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tempfile

from capture import ARGS, HERE, compile_one, digest, instrument, run, signature
from layerprobe import ALL, MIDDLE, program

NAMES = ("museum", "radio", "garden", "tests")
FIXED = {"control":0,"bf16-middle":MIDDLE,"bf16-all":ALL}
N = 1016


def texts():
    rooms="造纸 印刷 陶瓷 雕刻 水利 航海 建筑 书画".split()
    items="木模 青花瓷器 古地图 墨锭 石刻 铜镜 竹简 漆盒".split()
    clauses=["工作人员会带领观众参加拓印体验。","展柜里有一件刚完成修复的展品。",
             "本场讲解结束后，可以从东侧楼梯返回大堂。","周末加开一场面向小学生的工作坊。",
             "请在入口处领取放大镜，仔细观察纹样。"]
    notes=["博物馆暑期参观手册\n预约后请从北门进入。各展区的具体活动如下。"]
    for i in range(1,41):
        notes.append(f"第{i}场，{rooms[i*5%8]}馆，{9+i%7}点开始。重点展品为{items[(i*3+2)%8]}。"
                     +clauses[i%len(clauses)])
    yield "museum", "\n".join(notes), "\n\n根据手册，给第一次来馆的小朋友写三条参观建议。第一条，"
    team="林岚 老赵 徐工 周老师 小谢 叶博士".split()
    answers=["我先把采样间隔调到五秒，你去核对时钟。","现在信号正常，我们再做一轮记录。",
             "线缆已经接好，请大家离开天线附近。","刚才那次脉冲有些奇怪，需要把原始数据保留下来。",
             "山顶的风小了一点，我们可以继续观测。","我已经联系了东面的观测站，等他们回复。"]
    notes=["山顶无线电观测站，夜班交接记录。"]
    for i in range(45):
        notes.append(f"[{20+(i//15)}时{i*4%60}分] {team[i*5%6]}说：“{answers[(i*17+i//3)%6]}”")
    yield "radio", "\n".join(notes), "\n\n第二天清晨，站长打开交接记录，发现最需要核实的是"
    crops="spinach lettuce carrots onions beans cabbage peppers peas".split()
    notes=["Field notes from a community garden, recorded by the volunteers."]
    for i in range(1,80):
        crop=crops[(i*3+i//4)%8]
        notes.append([f"On day {i} we removed weeds from the {crop} bed and checked the water meter.",
                      f"A short shower on day {i} left {3+i%11} mm of rain. We skipped watering the {crop}.",
                      f"Day {i} was warm. The group planted {12+i%15} more rows of {crop} in the lower beds.",
                      f"Day {i}: the new shade cloth protected the {crop}, but some posts needed replacing."
                      ][i%4])
    yield "garden","\n".join(notes),"\n\nThe next volunteer needs a short list of jobs. First, check"
    notes=["def adjust(x, offset):","    return max(0, x + offset)",""]
    for i in range(75):
        x=i*13%33
        b=i*3%23-11
        notes.extend([f"def test_run_{i}():",f"    assert adjust({x}, {b}) == {max(0,x+b)}",""])
    yield "tests","\n".join(notes),"\n\n# Additional tests for the boundary at zero\ndef test_zero():"


def make_inputs(tokenizer, dest):
    from tokenizers import Tokenizer
    import tokenizers
    t=Tokenizer.from_file(str(tokenizer))
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"source.txt").write_text(f"tokenizers {tokenizers.__version__}\n{digest(tokenizer)}  tokenizer.json\n")
    for name,prefix,tail in texts():
        end=t.encode(tail,add_special_tokens=False).ids
        ids=t.encode(prefix,add_special_tokens=False).ids[:N-len(end)]+end
        if not 0<len(end)<N or len(ids)!=N:
            raise ValueError(name)
        (dest/(name+".txt")).write_text(" ".join(map(str,ids))+"\n")


def execute(model, inputs, out):
    out.mkdir(parents=True,exist_ok=False)
    data=out/"raw"
    data.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        traced, packed=t/"trace.c",t/"tier.c"
        traced.write_text(instrument())
        packed.write_text(program())
        native, capture, tier=t/"native",t/"capture",t/"tier"
        for src,binary in [("run.c",native),(traced,capture),(packed,tier)]:
            compile_one(src,binary)
        files=[Path(__file__),HERE/"tier.h",model,Path(str(model)+".sums"),traced,packed,native,capture,tier]
        (data/"inputs.sha256").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))
        for name in NAMES:
            print(name,"dense",flush=True)
            job=t/name
            job.mkdir()
            dest=data/name
            dest.mkdir()
            ids=list(map(int,(inputs/(name+".txt")).read_text().split()))
            if len(ids)!=N:
                raise ValueError("prompt length")
            ref=run(native,model,ids,dest/"native.txt",job)
            print(name,"capture",flush=True)
            if ref!=run(capture,model,ids,dest/"capture.txt",job):
                raise ValueError("capture disagreement")
            state=out/(name+".f32")
            (job/"state.f32").rename(state)
            (job/"prefix.f32").symlink_to(state)
            (dest/"state.sha256").write_text(f"{digest(state)}  {state.name}\n")
            targets=[line.split()[1] for line in ref[0]]
            steps=len(targets)-1
            if steps==0:
                print(name,"no decode target",flush=True)
                continue
            for label,mask in FIXED.items():
                for free in (0,1):
                    title=f"{mask:06x} 000000 shared 256 64 {steps} {free} "+" ".join(targets)+"\n"
                    p=subprocess.run([tier,*ARGS,model,*map(str,ids)],input=title,cwd=job,text=True,
                                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                    path=dest/(label+("-free" if free else "-forced")+".txt")
                    path.write_text("request "+title+p.stdout)
                    if p.returncode:
                        raise ValueError(p.stdout[-500:])
                    if label=="control" and signature(p.stdout)[1]!=ref[1][1:]:
                        raise ValueError("control changed")
            print(name,"done",steps,"targets",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--model",type=Path)
    a=p.parse_args()
    if a.tokenizer:
        make_inputs(a.tokenizer,a.inputs)
    if a.model and a.out:
        execute(a.model.resolve(),a.inputs,a.out.resolve())
