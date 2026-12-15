"""生成两张真实运行截图 (中文用微软雅黑渲染)."""
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHOT_DIR = os.path.join(ROOT, "screenshots")
os.makedirs(SHOT_DIR, exist_ok=True)
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


def run(cmd):
    # 历史踩坑: 必须 stderr=STDOUT 才能捕获 unittest 输出
    return subprocess.run(
        cmd, cwd=ROOT, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )


def make_canvas(title, lines, width=1000, line_h=30):
    height = 90 + line_h * len(lines) + 40
    img = Image.new("RGB", (width, height), (18, 20, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 64], fill=(35, 42, 60))
    draw.text((24, 16), title, font=font(24), fill=(120, 200, 255))
    y = 84
    for line in lines:
        draw.text((28, y), line[:110], font=font(17), fill=(210, 220, 235))
        y += line_h
    return img


def shot_demo():
    r = run([sys.executable, os.path.join("src", "hybrid_memory.py")])
    lines = r.stdout.splitlines()
    img = make_canvas("hybrid-memory-retriever  ·  Demo 实跑输出", lines)
    img.save(os.path.join(SHOT_DIR, "01-demo.png"))
    print("saved 01-demo.png, lines:", len(lines))


def shot_tests():
    r = run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])
    lines = r.stdout.splitlines()
    tail = lines[-14:]
    colored = []
    for line in tail:
        if "OK" in line or "Ran " in line:
            colored.append(">>> " + line)
        else:
            colored.append(line)
    img = make_canvas("hybrid-memory-retriever  ·  unittest 验证", colored)
    img.save(os.path.join(SHOT_DIR, "02-tests.png"))
    print("saved 02-tests.png, rc:", r.returncode)
    if r.returncode != 0:
        print(r.stdout)
        raise SystemExit("tests failed")


if __name__ == "__main__":
    shot_demo()
    shot_tests()
